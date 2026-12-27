#include "stratum/plugin/plugin_manager.hpp"

#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <system_error>
#include <unordered_map>
#include <utility>

struct StratumPluginContext {
    stratum::plugin::PluginManager* manager = nullptr;
    void* plugin_ptr = nullptr;
};

namespace stratum::plugin {

namespace {

std::atomic<uint64_t> g_plugin_temp_seq{1ULL};
constexpr uint64_t kMaxPluginLibraryBytes = 128ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxPluginAllocAlign = 65536u;
constexpr size_t kMcpResponseCapBytes = 256u * 1024u;
constexpr size_t kErrorBufCapBytes = 4096u;
constexpr size_t kPathBufCapBytes = 4096u;
constexpr size_t kGlslBufCapBytes = 16384u;

[[nodiscard]] bool is_reserved_builtin_cli_command(std::string_view name) noexcept {
    static constexpr std::array<std::string_view, 21> kReservedCli = {
        "run", "editor", "bench", "mcp", "tool", "plugin",
        "init", "inspect", "add", "set", "remove", "validate",
        "build", "cook", "assets", "import", "partition",
        "help", "-h", "--help", "--plugin"
    };
    return std::find(kReservedCli.begin(), kReservedCli.end(), name) != kReservedCli.end();
}

[[nodiscard]] bool is_reserved_builtin_mcp_tool(std::string_view name) noexcept {
    static constexpr std::array<std::string_view, 14> kReservedMcp = {
        "scene.query", "scene.patch", "scene.diff", "scene.rollback",
        "asset.import", "runtime.play", "runtime.step", "runtime.inspect",
        "runtime.assert", "render.capture", "physics.debug", "profiler.capture",
        "editor.undo", "project.package"
    };
    return std::find(kReservedMcp.begin(), kReservedMcp.end(), name) != kReservedMcp.end();
}

[[nodiscard]] size_t safe_cstr_len(const char* s, size_t cap) noexcept {
    if (!s || cap == 0u) return 0u;
    size_t n = 0u;
    while (n < cap && s[n] != '\0') {
        ++n;
    }
    return n;
}

std::filesystem::path make_unique_plugin_temp_path(const std::filesystem::path& src_path) {
    const uint64_t seq = g_plugin_temp_seq.fetch_add(1ULL, std::memory_order_relaxed);
    const uint64_t pid = core::os_pid();
    std::string ext = src_path.extension().string();
    if (ext.empty()) {
        ext = std::string(core::os_shared_library_extension());
    }
    return core::os_temp_dir() /
           ("stratum_plugin_" + std::to_string(pid) + "_" + std::to_string(seq) + ext);
}

std::string normalize_extension(std::string_view ext) {
    if (ext.empty()) {
        return {};
    }
    std::string out;
    out.reserve(ext.size() + 1u);
    if (ext.front() != '.') {
        out.push_back('.');
    }
    for (char c : ext) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

struct BtHostBridge {
    const ai::BtNode* node = nullptr;
    ai::BtTickContext* tick_ctx = nullptr;
};

const char* bt_bridge_get_arg(void* host_bt_ctx, const char* key) {
    auto* bridge = static_cast<BtHostBridge*>(host_bt_ctx);
    if (!bridge || !bridge->node || !key) {
        return nullptr;
    }
    auto it = bridge->node->custom_args.find(key);
    return (it != bridge->node->custom_args.end()) ? it->second.c_str() : nullptr;
}

int32_t bt_bridge_bb_set_string(void* host_bt_ctx, const char* key, const char* value) {
    auto* bridge = static_cast<BtHostBridge*>(host_bt_ctx);
    if (!bridge || !bridge->tick_ctx || !bridge->tick_ctx->blackboard || !key || !value) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    return bridge->tick_ctx->blackboard->set_string(key, value)
        ? STRATUM_PLUGIN_OK
        : STRATUM_PLUGIN_ERR_INTERNAL;
}

int32_t bt_bridge_bb_set_float(void* host_bt_ctx, const char* key, float value) {
    auto* bridge = static_cast<BtHostBridge*>(host_bt_ctx);
    if (!bridge || !bridge->tick_ctx || !bridge->tick_ctx->blackboard || !key) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    return bridge->tick_ctx->blackboard->set_float(key, value)
        ? STRATUM_PLUGIN_OK
        : STRATUM_PLUGIN_ERR_INTERNAL;
}

int32_t bt_bridge_bb_set_int(void* host_bt_ctx, const char* key, int32_t value) {
    auto* bridge = static_cast<BtHostBridge*>(host_bt_ctx);
    if (!bridge || !bridge->tick_ctx || !bridge->tick_ctx->blackboard || !key) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    return bridge->tick_ctx->blackboard->set_int(key, value)
        ? STRATUM_PLUGIN_OK
        : STRATUM_PLUGIN_ERR_INTERNAL;
}

int32_t bt_bridge_bb_set_bool(void* host_bt_ctx, const char* key, int32_t value) {
    auto* bridge = static_cast<BtHostBridge*>(host_bt_ctx);
    if (!bridge || !bridge->tick_ctx || !bridge->tick_ctx->blackboard || !key) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    return bridge->tick_ctx->blackboard->set_bool(key, value != 0)
        ? STRATUM_PLUGIN_OK
        : STRATUM_PLUGIN_ERR_INTERNAL;
}

int32_t bt_bridge_bb_get_float(void* host_bt_ctx, const char* key, float* out_value) {
    auto* bridge = static_cast<BtHostBridge*>(host_bt_ctx);
    if (!bridge || !bridge->tick_ctx || !bridge->tick_ctx->blackboard || !key || !out_value) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (auto v = bridge->tick_ctx->blackboard->get_float(key)) {
        *out_value = *v;
        return STRATUM_PLUGIN_OK;
    }
    return STRATUM_PLUGIN_ERR_NOT_FOUND;
}

int32_t bt_bridge_bb_get_int(void* host_bt_ctx, const char* key, int32_t* out_value) {
    auto* bridge = static_cast<BtHostBridge*>(host_bt_ctx);
    if (!bridge || !bridge->tick_ctx || !bridge->tick_ctx->blackboard || !key || !out_value) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (auto v = bridge->tick_ctx->blackboard->get_int(key)) {
        *out_value = *v;
        return STRATUM_PLUGIN_OK;
    }
    return STRATUM_PLUGIN_ERR_NOT_FOUND;
}

struct CliStreamCapture {
    std::string* out_stdout = nullptr;
    std::string* out_stderr = nullptr;
};

void cli_write_stdout(const char* text, size_t len, void* stream_ctx) {
    auto* cap = static_cast<CliStreamCapture*>(stream_ctx);
    if (!text || len == 0u) return;
    if (cap && cap->out_stdout) {
        cap->out_stdout->append(text, len);
    } else {
        std::fwrite(text, 1u, len, stdout);
    }
}

void cli_write_stderr(const char* text, size_t len, void* stream_ctx) {
    auto* cap = static_cast<CliStreamCapture*>(stream_ctx);
    if (!text || len == 0u) return;
    if (cap && cap->out_stderr) {
        cap->out_stderr->append(text, len);
    } else {
        std::fwrite(text, 1u, len, stderr);
    }
}

} // namespace

struct PluginManager::LoadedPlugin {
    struct RegisteredSystem {
        std::string name;
        StratumPluginPhase phase = STRATUM_PLUGIN_PHASE_FIXED_UPDATE;
        StratumPluginSystemFn fn = nullptr;
        void* user_data = nullptr;
    };

    struct RegisteredCli {
        std::string name;
        std::string help;
        StratumPluginCliCommandFn fn = nullptr;
        void* user_data = nullptr;
    };

    struct RegisteredPanel {
        std::string title;
        StratumPluginEditorPanelFn draw_fn = nullptr;
        void* user_data = nullptr;
    };

    struct RegisteredMcpTool {
        std::string name;
        std::string description;
        scene::JsonValue input_schema;
        StratumPluginMcpToolFn call_fn = nullptr;
        void* user_data = nullptr;
    };

    struct RegisteredBtNode {
        std::string type_name;
        StratumPluginBtLeafFn tick_fn = nullptr;
        void* user_data = nullptr;
    };

    StratumPluginContext ctx{};
    std::string name;
    std::string version;
    std::filesystem::path source_path;
    std::filesystem::path temp_lib_path;
    void* dl_handle = nullptr;
    const StratumPluginDesc* desc = nullptr;
    uint32_t reload_count = 0u;
    bool in_on_load = false;

    std::atomic<uint64_t> live_alloc_bytes{0ULL};
    std::atomic<uint64_t> total_allocs{0ULL};
    std::atomic<uint64_t> total_frees{0ULL};
    std::mutex alloc_mutex;
    std::unordered_map<void*, size_t> active_allocs;

    std::vector<RegisteredComponentInfo> components;
    std::vector<RegisteredSystem> systems;
    std::vector<std::string> asset_importer_exts;
    std::vector<RegisteredCli> cli_commands;
    std::vector<RegisteredPanel> editor_panels;
    std::vector<RegisteredMcpTool> mcp_tools;
    std::vector<RegisteredBtNode> bt_nodes;
    std::vector<std::string> material_node_types;
    std::vector<RegisteredUpscalerProviderInfo> upscaler_providers;
};

struct PluginManager::StagedLibrary {
    std::filesystem::path source_path;
    std::filesystem::path temp_lib_path;
    void* dl_handle = nullptr;
    const StratumPluginDesc* desc = nullptr;
};

PluginManager::PluginManager() {
    host_vtable_.api_version = STRATUM_PLUGIN_API_VERSION;
    host_vtable_.struct_size = static_cast<uint32_t>(sizeof(StratumPluginHost));
    host_vtable_.register_component = &PluginManager::host_register_component;
    host_vtable_.register_system = &PluginManager::host_register_system;
    host_vtable_.register_asset_importer = &PluginManager::host_register_asset_importer;
    host_vtable_.register_cli_command = &PluginManager::host_register_cli_command;
    host_vtable_.register_editor_panel = &PluginManager::host_register_editor_panel;
    host_vtable_.register_mcp_tool = &PluginManager::host_register_mcp_tool;
    host_vtable_.register_bt_node = &PluginManager::host_register_bt_node;
    host_vtable_.register_material_node = &PluginManager::host_register_material_node;
    host_vtable_.log = &PluginManager::host_log;
    host_vtable_.alloc = &PluginManager::host_alloc;
    host_vtable_.free = &PluginManager::host_free;
    host_vtable_.register_upscaler_provider = &PluginManager::host_register_upscaler_provider;
}

PluginManager::~PluginManager() {
    unload_all();
}

LoadedPluginInfo PluginManager::summarize(const LoadedPlugin& plugin) const {
    LoadedPluginInfo info{};
    info.name = plugin.name;
    info.version = plugin.version;
    info.source_path = plugin.source_path;
    info.api_version = plugin.desc ? plugin.desc->api_version : 0u;
    info.reload_count = plugin.reload_count;
    info.live_alloc_bytes = plugin.live_alloc_bytes.load(std::memory_order_relaxed);
    info.component_count = plugin.components.size();
    info.system_count = plugin.systems.size();
    info.asset_importer_count = plugin.asset_importer_exts.size();
    info.cli_command_count = plugin.cli_commands.size();
    info.editor_panel_count = plugin.editor_panels.size();
    info.mcp_tool_count = plugin.mcp_tools.size();
    info.bt_node_count = plugin.bt_nodes.size();
    info.material_node_count = plugin.material_node_types.size();
    info.upscaler_provider_count = plugin.upscaler_providers.size();
    return info;
}

void PluginManager::sync_plugin_bt_leaves_to_registry(const LoadedPlugin& plugin,
                                                     ai::BtLeafRegistry& reg) const {
    for (const auto& bn : plugin.bt_nodes) {
        StratumPluginBtLeafFn fn = bn.tick_fn;
        void* ud = bn.user_data;
        reg.register_leaf_node(
            bn.type_name,
            [fn, ud](const ai::BtNode& node,
                     float dt,
                     ai::BtTickContext& ctx,
                     ai::BtNodeMemory& mem) -> ai::BtStatus {
                BtHostBridge bridge{&node, &ctx};
                StratumPluginBtContext pctx{};
                pctx.agent_entity_packed = ctx.agent.packed();
                pctx.dt = dt;
                pctx.node_name = node.name.c_str();
                pctx.custom_type = node.custom_type.c_str();
                pctx.get_arg = &bt_bridge_get_arg;
                pctx.bb_set_string = &bt_bridge_bb_set_string;
                pctx.bb_set_float = &bt_bridge_bb_set_float;
                pctx.bb_set_int = &bt_bridge_bb_set_int;
                pctx.bb_set_bool = &bt_bridge_bb_set_bool;
                pctx.bb_get_float = &bt_bridge_bb_get_float;
                pctx.bb_get_int = &bt_bridge_bb_get_int;
                pctx.mem_f0 = &mem.custom_f0;
                pctx.mem_i0 = &mem.custom_i0;
                pctx.host_bt_ctx = &bridge;

                const uint8_t raw = fn(&pctx, ud);
                if (raw == STRATUM_PLUGIN_BT_SUCCESS) return ai::BtStatus::Success;
                if (raw == STRATUM_PLUGIN_BT_RUNNING) return ai::BtStatus::Running;
                return ai::BtStatus::Failure;
            });
    }
}

void PluginManager::unregister_plugin_hooks(LoadedPlugin& plugin) noexcept {
    // 1. Unregister global custom asset importers
    for (const std::string& ext : plugin.asset_importer_exts) {
        (void)assets::global_custom_asset_importers().unregister_importer(ext);
    }
    plugin.asset_importer_exts.clear();

    // 2. Unregister global custom material nodes
    for (const std::string& mat_type : plugin.material_node_types) {
        (void)scene::global_custom_material_node_registry().unregister_node(mat_type);
    }
    plugin.material_node_types.clear();

    // 3. Unregister BT leaf nodes from every attached BtLeafRegistry
    for (ai::BtLeafRegistry* reg : attached_bt_registries_) {
        if (!reg) continue;
        for (const auto& bn : plugin.bt_nodes) {
            (void)reg->unregister_leaf_node(bn.type_name);
        }
    }
    plugin.bt_nodes.clear();

    // 4. Clear manager-local hooks so no dangling callback pointers remain
    plugin.systems.clear();
    plugin.cli_commands.clear();
    plugin.editor_panels.clear();
    plugin.mcp_tools.clear();
    plugin.components.clear();
    plugin.upscaler_providers.clear();
}

void PluginManager::destroy_plugin_instance(LoadedPlugin& plugin, bool call_on_unload) noexcept {
    plugin.in_on_load = false;
    unregister_plugin_hooks(plugin);

    if (call_on_unload && plugin.desc && plugin.desc->on_unload) {
        plugin.desc->on_unload(&plugin.ctx);
    }

    std::unordered_map<void*, size_t> leaked_allocs;
    {
        std::lock_guard<std::mutex> lock(plugin.alloc_mutex);
        leaked_allocs.swap(plugin.active_allocs);
    }
    if (!leaked_allocs.empty()) {
        uint64_t leaked_bytes = 0ULL;
        for (const auto& entry : leaked_allocs) {
            leaked_bytes += entry.second;
        }
        core::log_warn("PluginManager",
                       "Plugin '{}' left {} allocation(s) ({} bytes) via host->alloc after unload; reclaiming",
                       plugin.name, leaked_allocs.size(), leaked_bytes);
        for (const auto& entry : leaked_allocs) {
            tracked_free(entry.first, entry.second, MemoryTag::Plugin);
        }
    }
    plugin.live_alloc_bytes.store(0ULL, std::memory_order_relaxed);

    plugin.desc = nullptr;
    if (plugin.dl_handle) {
        core::os_unload_library(plugin.dl_handle);
        plugin.dl_handle = nullptr;
    }
    if (!plugin.temp_lib_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(plugin.temp_lib_path, ec);
        plugin.temp_lib_path.clear();
    }
}

Result<PluginManager::StagedLibrary> PluginManager::open_and_validate_library(
    const std::filesystem::path& library_path,
    std::optional<std::string_view> expected_name,
    bool reject_duplicate_loaded) const {
    if (library_path.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Plugin library path cannot be empty"));
    }

    std::error_code ec;
    if (!std::filesystem::exists(library_path, ec) ||
        !std::filesystem::is_regular_file(library_path, ec)) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Plugin library not found: " + library_path.string()));
    }

    const uint64_t file_bytes = std::filesystem::file_size(library_path, ec);
    if (ec || file_bytes == 0ULL || file_bytes > kMaxPluginLibraryBytes) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Plugin library size out of valid bounds: " + library_path.string()));
    }

    // Copy library to a unique temp path so live hot-reload works safely on Linux & Windows
    const std::filesystem::path temp_path = make_unique_plugin_temp_path(library_path);
    if (!std::filesystem::copy_file(library_path, temp_path,
                                    std::filesystem::copy_options::overwrite_existing, ec) || ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed copying plugin library to temp path '" + temp_path.string() + "': " + ec.message()));
    }

    auto cleanup_temp = [&]() noexcept {
        std::error_code rm_ec;
        std::filesystem::remove(temp_path, rm_ec);
    };

    auto handle_res = core::os_load_library(temp_path);
    if (!handle_res) {
        cleanup_temp();
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            "Failed loading plugin '" + library_path.string() + "': " + handle_res.error().message));
    }
    void* dl_handle = *handle_res;

    auto sym_res = core::os_get_symbol(dl_handle, "stratum_plugin_get_descriptor");
    if (!sym_res) {
        core::os_unload_library(dl_handle);
        cleanup_temp();
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            "Missing symbol 'stratum_plugin_get_descriptor' in '" + library_path.string() + "'"));
    }

    StratumPluginGetDescriptorFn get_desc = nullptr;
    void* raw_sym = *sym_res;
    std::memcpy(&get_desc, &raw_sym, sizeof(get_desc));

    const StratumPluginDesc* desc = get_desc ? get_desc() : nullptr;
    if (!desc) {
        core::os_unload_library(dl_handle);
        cleanup_temp();
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            "stratum_plugin_get_descriptor() returned null in '" + library_path.string() + "'"));
    }

    if (desc->api_version != STRATUM_PLUGIN_API_VERSION) {
        const uint32_t found_ver = desc->api_version;
        core::os_unload_library(dl_handle);
        cleanup_temp();
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            std::format("Plugin ABI version mismatch for '{}': got {}, expected {}",
                        library_path.string(), found_ver, STRATUM_PLUGIN_API_VERSION)));
    }

    if (!desc->name || desc->name[0] == '\0' ||
        !desc->version || desc->version[0] == '\0' ||
        !desc->on_load || !desc->on_unload) {
        core::os_unload_library(dl_handle);
        cleanup_temp();
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            "Plugin descriptor has missing name, version, on_load, or on_unload callback in '" +
            library_path.string() + "'"));
    }

    if (expected_name.has_value() && std::string_view(desc->name) != *expected_name) {
        const std::string got_name(desc->name);
        core::os_unload_library(dl_handle);
        cleanup_temp();
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            "Plugin reload name mismatch: expected '" + std::string(*expected_name) +
            "', got '" + got_name + "'"));
    }

    if (reject_duplicate_loaded && is_loaded(desc->name)) {
        const std::string dup_name(desc->name);
        core::os_unload_library(dl_handle);
        cleanup_temp();
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Plugin already loaded: '" + dup_name + "'"));
    }

    return StagedLibrary{library_path, temp_path, dl_handle, desc};
}

Result<LoadedPluginInfo> PluginManager::activate_staged_library(
    StagedLibrary&& staged,
    uint32_t reload_count,
    const std::filesystem::path& override_source_path) {
    auto plugin = std::make_unique<LoadedPlugin>();
    plugin->ctx.manager = this;
    plugin->ctx.plugin_ptr = plugin.get();
    plugin->name = staged.desc->name;
    plugin->version = staged.desc->version;
    plugin->source_path = override_source_path.empty() ? staged.source_path : override_source_path;
    plugin->temp_lib_path = std::move(staged.temp_lib_path);
    plugin->dl_handle = staged.dl_handle;
    plugin->desc = staged.desc;
    plugin->reload_count = reload_count;

    plugin->in_on_load = true;
    const int32_t rc = plugin->desc->on_load(&host_vtable_, &plugin->ctx);
    plugin->in_on_load = false;
    if (rc != STRATUM_PLUGIN_OK) {
        const std::string failed_name = plugin->name;
        // Transactional rollback: undo EVERY partial registration and reclaim any leaked host->alloc
        destroy_plugin_instance(*plugin, false);
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            std::format("Plugin '{}' on_load() failed with error code {}", failed_name, rc)));
    }

    // Sync registered BT leaves to any currently attached BtLeafRegistry instances
    for (ai::BtLeafRegistry* reg : attached_bt_registries_) {
        if (reg) {
            sync_plugin_bt_leaves_to_registry(*plugin, *reg);
        }
    }

    const LoadedPluginInfo info = summarize(*plugin);
    plugins_.push_back(std::move(plugin));
    return info;
}

Result<LoadedPluginInfo> PluginManager::load_plugin(const std::filesystem::path& library_path) {
    auto staged = open_and_validate_library(library_path, std::nullopt, true);
    if (!staged) {
        return std::unexpected(staged.error());
    }
    return activate_staged_library(std::move(*staged), 0u);
}

Status PluginManager::unload_plugin(std::string_view plugin_name) {
    auto it = std::find_if(plugins_.begin(), plugins_.end(),
                           [&](const std::unique_ptr<LoadedPlugin>& p) {
                               return p && p->name == plugin_name;
                           });
    if (it == plugins_.end()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Plugin not loaded: " + std::string(plugin_name)));
    }

    std::unique_ptr<LoadedPlugin> owned = std::move(*it);
    plugins_.erase(it);
    destroy_plugin_instance(*owned, true);
    return {};
}

Result<LoadedPluginInfo> PluginManager::reload_plugin(
    std::string_view plugin_name,
    const std::filesystem::path& new_library_path) {
    auto it = std::find_if(plugins_.begin(), plugins_.end(),
                           [&](const std::unique_ptr<LoadedPlugin>& p) {
                               return p && p->name == plugin_name;
                           });
    if (it == plugins_.end()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Plugin not loaded for reload: " + std::string(plugin_name)));
    }

    const std::filesystem::path old_source_path = (*it)->source_path;
    const std::filesystem::path old_temp_path = (*it)->temp_lib_path;
    const uint32_t old_reload_count = (*it)->reload_count;
    const std::filesystem::path target_path =
        new_library_path.empty() ? old_source_path : new_library_path;

    // 1. Pre-validate replacement binary (existence, dlopen, descriptor, ABI version,
    //    required fields, AND matching plugin name) BEFORE unloading the live plugin!
    auto staged = open_and_validate_library(target_path, plugin_name, false);
    if (!staged) {
        return std::unexpected(staged.error());
    }

    // 2. Snapshot the currently running binary copy so rollback works even on in-place overwrite.
    std::filesystem::path rollback_backup_path;
    if (!old_temp_path.empty()) {
        std::error_code ec;
        const std::filesystem::path candidate_backup = make_unique_plugin_temp_path(old_source_path);
        if (std::filesystem::copy_file(old_temp_path, candidate_backup,
                                       std::filesystem::copy_options::overwrite_existing, ec) && !ec) {
            rollback_backup_path = candidate_backup;
        }
    }
    auto cleanup_rollback_backup = [&]() noexcept {
        if (!rollback_backup_path.empty()) {
            std::error_code rm_ec;
            std::filesystem::remove(rollback_backup_path, rm_ec);
            rollback_backup_path.clear();
        }
    };

    // 3. Unload old live plugin so global registries are free for the replacement on_load().
    std::unique_ptr<LoadedPlugin> old_owned = std::move(*it);
    plugins_.erase(it);
    destroy_plugin_instance(*old_owned, true);
    old_owned.reset();

    // 4. Activate the pre-validated replacement plugin.
    auto activated = activate_staged_library(std::move(*staged), old_reload_count + 1u);
    if (activated) {
        cleanup_rollback_backup();
        return activated;
    }

    // 5. Replacement on_load() failed: roll back by restoring the previous plugin cleanly!
    const std::filesystem::path restore_src =
        !rollback_backup_path.empty() ? rollback_backup_path : old_source_path;
    auto rollback_staged = open_and_validate_library(restore_src, plugin_name, false);
    if (rollback_staged) {
        auto restored = activate_staged_library(
            std::move(*rollback_staged), old_reload_count, old_source_path);
        if (!restored) {
            core::log_warn("PluginManager",
                           "Rollback re-activation of plugin '{}' failed: {}",
                           plugin_name, restored.error().message);
        }
    } else {
        core::log_warn("PluginManager",
                       "Rollback open of previous plugin '{}' failed: {}",
                       plugin_name, rollback_staged.error().message);
    }
    cleanup_rollback_backup();
    return std::unexpected(activated.error());
}

void PluginManager::unload_all() noexcept {
    while (!plugins_.empty()) {
        std::unique_ptr<LoadedPlugin> owned = std::move(plugins_.back());
        plugins_.pop_back();
        if (owned) {
            destroy_plugin_instance(*owned, true);
        }
    }
}

void PluginManager::tick_systems(StratumPluginPhase phase,
                                 float dt,
                                 double sim_time,
                                 uint64_t fixed_tick,
                                 uint32_t entity_count,
                                 void* runtime_opaque) {
    StratumPluginSystemContext sctx{};
    sctx.dt = dt;
    sctx.sim_time = sim_time;
    sctx.fixed_tick = fixed_tick;
    sctx.entity_count = entity_count;
    sctx.runtime_opaque = runtime_opaque;

    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& sys : plugin->systems) {
            if (sys.phase == phase && sys.fn) {
                sys.fn(&sctx, sys.user_data);
            }
        }
    }
}

void PluginManager::attach_bt_registry(ai::BtLeafRegistry* registry) {
    if (!registry) {
        return;
    }
    if (std::find(attached_bt_registries_.begin(), attached_bt_registries_.end(), registry) !=
        attached_bt_registries_.end()) {
        return;
    }
    attached_bt_registries_.push_back(registry);
    for (const auto& plugin : plugins_) {
        if (plugin) {
            sync_plugin_bt_leaves_to_registry(*plugin, *registry);
        }
    }
}

void PluginManager::detach_bt_registry(ai::BtLeafRegistry* registry) noexcept {
    if (!registry) {
        return;
    }
    auto it = std::find(attached_bt_registries_.begin(), attached_bt_registries_.end(), registry);
    if (it == attached_bt_registries_.end()) {
        return;
    }
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& bn : plugin->bt_nodes) {
            (void)registry->unregister_leaf_node(bn.type_name);
        }
    }
    attached_bt_registries_.erase(it);
}

bool PluginManager::has_cli_command(std::string_view name) const noexcept {
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& cmd : plugin->cli_commands) {
            if (cmd.name == name) {
                return true;
            }
        }
    }
    return false;
}

std::vector<RegisteredCliCommandInfo> PluginManager::cli_commands() const {
    std::vector<RegisteredCliCommandInfo> out;
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& cmd : plugin->cli_commands) {
            out.push_back(RegisteredCliCommandInfo{plugin->name, cmd.name, cmd.help});
        }
    }
    return out;
}

Result<int32_t> PluginManager::run_cli_command(std::string_view name,
                                               const std::vector<std::string>& args,
                                               std::string* out_stdout,
                                               std::string* out_stderr) const {
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& cmd : plugin->cli_commands) {
            if (cmd.name == name && cmd.fn) {
                std::vector<const char*> c_argv;
                c_argv.reserve(args.size() + 1u);
                c_argv.push_back(cmd.name.c_str());
                for (const std::string& a : args) {
                    c_argv.push_back(a.c_str());
                }

                CliStreamCapture cap{out_stdout, out_stderr};
                StratumPluginCliContext cctx{};
                cctx.argc = static_cast<int>(c_argv.size());
                cctx.argv = c_argv.data();
                cctx.write_stdout = &cli_write_stdout;
                cctx.write_stderr = &cli_write_stderr;
                cctx.stream_ctx = &cap;

                return cmd.fn(&cctx, cmd.user_data);
            }
        }
    }
    return std::unexpected(make_error(
        ErrorCode::NotFound, "Plugin CLI command not found: " + std::string(name)));
}

bool PluginManager::has_mcp_tool(std::string_view name) const noexcept {
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& t : plugin->mcp_tools) {
            if (t.name == name) {
                return true;
            }
        }
    }
    return false;
}

std::vector<RegisteredMcpToolInfo> PluginManager::mcp_tools() const {
    std::vector<RegisteredMcpToolInfo> out;
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& t : plugin->mcp_tools) {
            out.push_back(RegisteredMcpToolInfo{plugin->name, t.name, t.description, t.input_schema});
        }
    }
    return out;
}

Result<scene::JsonValue> PluginManager::call_mcp_tool(std::string_view name,
                                                      const scene::JsonValue& args) const {
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& t : plugin->mcp_tools) {
            if (t.name == name && t.call_fn) {
                const std::string args_str = scene::dump_json(args, 0);
                std::string out_buf(kMcpResponseCapBytes, '\0');
                std::string err_buf(kErrorBufCapBytes, '\0');
                size_t out_len = 0u;

                StratumPluginMcpCallContext mctx{};
                mctx.tool_name = t.name.c_str();
                mctx.args_json = args_str.c_str();
                mctx.out_json = out_buf.data();
                mctx.out_json_cap = out_buf.size();
                mctx.out_json_len = &out_len;
                mctx.out_error = err_buf.data();
                mctx.out_error_cap = err_buf.size();

                const int32_t rc = t.call_fn(&mctx, t.user_data);
                if (rc != STRATUM_PLUGIN_OK) {
                    const size_t elen = safe_cstr_len(err_buf.data(), err_buf.size());
                    const std::string msg = (elen > 0u)
                        ? err_buf.substr(0u, elen)
                        : std::format("Plugin MCP tool '{}' failed (code {})", t.name, rc);
                    return std::unexpected(make_error(ErrorCode::PluginError, msg));
                }

                const size_t actual_len = (out_len > 0u && out_len < out_buf.size())
                    ? out_len
                    : safe_cstr_len(out_buf.data(), out_buf.size());
                const std::string_view json_view(out_buf.data(), actual_len);
                if (json_view.empty()) {
                    return scene::JsonValue::make_object();
                }
                auto parsed = scene::parse_json(json_view);
                if (!parsed) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        "Plugin MCP tool '" + t.name + "' returned invalid JSON: " + parsed.error().message));
                }
                return std::move(*parsed);
            }
        }
    }
    return std::unexpected(make_error(
        ErrorCode::NotFound, "Plugin MCP tool not found: " + std::string(name)));
}

std::vector<RegisteredEditorPanelInfo> PluginManager::editor_panels() const {
    std::vector<RegisteredEditorPanelInfo> out;
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& p : plugin->editor_panels) {
            out.push_back(RegisteredEditorPanelInfo{plugin->name, p.title, p.draw_fn, p.user_data});
        }
    }
    return out;
}

bool PluginManager::has_component(std::string_view name) const noexcept {
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& c : plugin->components) {
            if (c.name == name) {
                return true;
            }
        }
    }
    return false;
}

std::vector<RegisteredComponentInfo> PluginManager::registered_components() const {
    std::vector<RegisteredComponentInfo> out;
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& c : plugin->components) {
            out.push_back(c);
        }
    }
    return out;
}

bool PluginManager::has_upscaler_provider(std::string_view name) const noexcept {
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& u : plugin->upscaler_providers) {
            if (u.name == name) {
                return true;
            }
        }
    }
    return false;
}

std::vector<RegisteredUpscalerProviderInfo> PluginManager::upscaler_providers() const {
    std::vector<RegisteredUpscalerProviderInfo> out;
    for (const auto& plugin : plugins_) {
        if (!plugin) continue;
        for (const auto& u : plugin->upscaler_providers) {
            out.push_back(u);
        }
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const RegisteredUpscalerProviderInfo& a, const RegisteredUpscalerProviderInfo& b) {
                         return a.priority > b.priority;
                     });
    return out;
}

size_t PluginManager::plugin_count() const noexcept {
    return plugins_.size();
}

bool PluginManager::is_loaded(std::string_view plugin_name) const noexcept {
    for (const auto& plugin : plugins_) {
        if (plugin && plugin->name == plugin_name) {
            return true;
        }
    }
    return false;
}

std::optional<LoadedPluginInfo> PluginManager::find_plugin(std::string_view plugin_name) const {
    for (const auto& plugin : plugins_) {
        if (plugin && plugin->name == plugin_name) {
            return summarize(*plugin);
        }
    }
    return std::nullopt;
}

std::vector<LoadedPluginInfo> PluginManager::loaded_plugins() const {
    std::vector<LoadedPluginInfo> out;
    out.reserve(plugins_.size());
    for (const auto& plugin : plugins_) {
        if (plugin) {
            out.push_back(summarize(*plugin));
        }
    }
    return out;
}

// --- Static Host VTable Trampolines ---

int32_t PluginManager::host_register_component(StratumPluginContext* ctx,
                                               const StratumPluginComponentDesc* desc) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !desc || !desc->name || desc->name[0] == '\0') {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* mgr = ctx->manager;
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (mgr->has_component(desc->name)) {
        return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
    }
    for (const auto& c : plugin->components) {
        if (c.name == desc->name) {
            return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
        }
    }

    RegisteredComponentInfo info{};
    info.plugin_name = plugin->name;
    info.name = desc->name;
    info.data_size = desc->data_size;
    info.data_align = std::max<uint32_t>(desc->data_align, 1u);
    info.schema_json = desc->schema_json ? desc->schema_json : "{}";
    plugin->components.push_back(std::move(info));
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_system(StratumPluginContext* ctx,
                                            const char* name,
                                            uint32_t phase,
                                            StratumPluginSystemFn fn,
                                            void* user_data) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !name || name[0] == '\0' || !fn) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (phase != STRATUM_PLUGIN_PHASE_FIXED_UPDATE &&
        phase != STRATUM_PLUGIN_PHASE_VARIABLE_UPDATE) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    for (const auto& s : plugin->systems) {
        if (s.name == name) {
            return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
        }
    }
    plugin->systems.push_back(LoadedPlugin::RegisteredSystem{
        std::string(name),
        static_cast<StratumPluginPhase>(phase),
        fn,
        user_data
    });
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_asset_importer(StratumPluginContext* ctx,
                                                    const char* extension,
                                                    StratumPluginAssetImportFn fn,
                                                    void* user_data) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !extension || extension[0] == '\0' || !fn) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    const std::string ext = normalize_extension(extension);
    if (ext.size() <= 1u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (assets::global_custom_asset_importers().has_importer(ext)) {
        return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
    }

    const bool ok = assets::global_custom_asset_importers().register_importer(
        ext,
        [fn, user_data](const std::filesystem::path& source_path,
                        const std::filesystem::path& out_dir,
                        std::string_view asset_name) -> Result<std::filesystem::path> {
            const std::string src_s = source_path.string();
            const std::string out_s = out_dir.string();
            const std::string name_s(asset_name);
            std::string cooked_buf(kPathBufCapBytes, '\0');
            std::string err_buf(kErrorBufCapBytes, '\0');

            StratumPluginImportContext ictx{};
            ictx.source_path = src_s.c_str();
            ictx.out_dir = out_s.c_str();
            ictx.asset_name = name_s.c_str();
            ictx.out_cooked_path = cooked_buf.data();
            ictx.out_cooked_path_cap = cooked_buf.size();
            ictx.out_error = err_buf.data();
            ictx.out_error_cap = err_buf.size();

            const int32_t rc = fn(&ictx, user_data);
            if (rc != STRATUM_PLUGIN_OK) {
                const size_t elen = safe_cstr_len(err_buf.data(), err_buf.size());
                return std::unexpected(make_error(
                    ErrorCode::PluginError,
                    elen > 0u ? err_buf.substr(0u, elen) : "Plugin asset importer failed"));
            }
            const size_t plen = safe_cstr_len(cooked_buf.data(), cooked_buf.size());
            if (plen == 0u) {
                return std::unexpected(make_error(
                    ErrorCode::PluginError, "Plugin asset importer returned empty output path"));
            }
            return std::filesystem::path(cooked_buf.substr(0u, plen));
        });
    if (!ok) {
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    plugin->asset_importer_exts.push_back(ext);
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_cli_command(StratumPluginContext* ctx,
                                                 const char* name,
                                                 const char* help,
                                                 StratumPluginCliCommandFn fn,
                                                 void* user_data) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !name || name[0] == '\0' || !fn) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* mgr = ctx->manager;
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (is_reserved_builtin_cli_command(name) || mgr->has_cli_command(name)) {
        return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
    }
    for (const auto& c : plugin->cli_commands) {
        if (c.name == name) {
            return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
        }
    }
    plugin->cli_commands.push_back(LoadedPlugin::RegisteredCli{
        std::string(name),
        help ? std::string(help) : std::string{},
        fn,
        user_data
    });
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_editor_panel(StratumPluginContext* ctx,
                                                  const char* title,
                                                  StratumPluginEditorPanelFn draw_fn,
                                                  void* user_data) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !title || title[0] == '\0' || !draw_fn) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* mgr = ctx->manager;
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    for (const auto& existing : mgr->plugins_) {
        if (!existing) continue;
        for (const auto& p : existing->editor_panels) {
            if (p.title == title) {
                return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
            }
        }
    }
    for (const auto& p : plugin->editor_panels) {
        if (p.title == title) {
            return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
        }
    }
    plugin->editor_panels.push_back(LoadedPlugin::RegisteredPanel{
        std::string(title),
        draw_fn,
        user_data
    });
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_mcp_tool(StratumPluginContext* ctx,
                                              const char* name,
                                              const char* description,
                                              const char* input_schema_json,
                                              StratumPluginMcpToolFn call_fn,
                                              void* user_data) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !name || name[0] == '\0' || !call_fn) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* mgr = ctx->manager;
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (is_reserved_builtin_mcp_tool(name) || mgr->has_mcp_tool(name)) {
        return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
    }
    for (const auto& t : plugin->mcp_tools) {
        if (t.name == name) {
            return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
        }
    }

    scene::JsonValue schema = scene::JsonValue::make_object();
    schema.set("type", "object");
    schema.set("properties", scene::JsonValue::make_object());
    if (input_schema_json && input_schema_json[0] != '\0') {
        auto parsed = scene::parse_json(input_schema_json);
        if (!parsed || !parsed->is_object()) {
            return STRATUM_PLUGIN_ERR_INVALID_ARG;
        }
        schema = std::move(*parsed);
    }

    plugin->mcp_tools.push_back(LoadedPlugin::RegisteredMcpTool{
        std::string(name),
        description ? std::string(description) : std::string{},
        std::move(schema),
        call_fn,
        user_data
    });
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_bt_node(StratumPluginContext* ctx,
                                             const char* type_name,
                                             StratumPluginBtLeafFn tick_fn,
                                             void* user_data) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !type_name || type_name[0] == '\0' || !tick_fn) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* mgr = ctx->manager;
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    for (const auto& existing : mgr->plugins_) {
        if (!existing) continue;
        for (const auto& bn : existing->bt_nodes) {
            if (bn.type_name == type_name) {
                return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
            }
        }
    }
    for (const auto& bn : plugin->bt_nodes) {
        if (bn.type_name == type_name) {
            return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
        }
    }
    plugin->bt_nodes.push_back(LoadedPlugin::RegisteredBtNode{
        std::string(type_name),
        tick_fn,
        user_data
    });
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_material_node(StratumPluginContext* ctx,
                                                   const char* type_name,
                                                   StratumPluginMaterialNodeFn codegen_fn,
                                                   void* user_data) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !type_name || type_name[0] == '\0' || !codegen_fn) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (scene::global_custom_material_node_registry().has_node(type_name)) {
        return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
    }

    const std::string tname(type_name);
    const bool ok = scene::global_custom_material_node_registry().register_node(
        tname,
        [codegen_fn, user_data](const scene::CustomMaterialNodeEvalInput& ev_in)
            -> Result<scene::CustomMaterialNodeEvalOutput> {
            const std::string nname(ev_in.node_name);
            const std::string ctype(ev_in.custom_type);
            const std::string in_a(ev_in.input_a_glsl);
            const std::string in_b(ev_in.input_b_glsl);
            const std::string in_t(ev_in.input_t_glsl);

            std::string stmt_buf(kGlslBufCapBytes, '\0');
            std::string expr_buf(kGlslBufCapBytes, '\0');
            std::string err_buf(kErrorBufCapBytes, '\0');
            uint8_t out_pin_type = STRATUM_PLUGIN_MAT_PIN_VEC3;
            float out_scalar = 1.0f;

            StratumPluginMaterialCodegenContext mctx{};
            mctx.node_id = ev_in.node_id;
            mctx.node_name = nname.c_str();
            mctx.custom_type = ctype.c_str();
            mctx.input_a_glsl = in_a.c_str();
            mctx.input_b_glsl = in_b.c_str();
            mctx.input_t_glsl = in_t.c_str();
            mctx.param_a = ev_in.param_a;
            mctx.param_b = ev_in.param_b;
            mctx.param_t = ev_in.param_t;
            mctx.cpu_a[0] = ev_in.cpu_a.x;
            mctx.cpu_a[1] = ev_in.cpu_a.y;
            mctx.cpu_a[2] = ev_in.cpu_a.z;
            mctx.cpu_b[0] = ev_in.cpu_b.x;
            mctx.cpu_b[1] = ev_in.cpu_b.y;
            mctx.cpu_b[2] = ev_in.cpu_b.z;
            mctx.cpu_t = ev_in.cpu_t;
            mctx.out_glsl_stmt = stmt_buf.data();
            mctx.out_glsl_stmt_cap = stmt_buf.size();
            mctx.out_glsl_expr = expr_buf.data();
            mctx.out_glsl_expr_cap = expr_buf.size();
            mctx.out_pin_type = &out_pin_type;
            mctx.out_cpu_rgb[0] = 1.0f;
            mctx.out_cpu_rgb[1] = 1.0f;
            mctx.out_cpu_rgb[2] = 1.0f;
            mctx.out_cpu_scalar = &out_scalar;
            mctx.out_error = err_buf.data();
            mctx.out_error_cap = err_buf.size();

            const int32_t rc = codegen_fn(&mctx, user_data);
            if (rc != STRATUM_PLUGIN_OK) {
                const size_t elen = safe_cstr_len(err_buf.data(), err_buf.size());
                return std::unexpected(make_error(
                    ErrorCode::PluginError,
                    elen > 0u ? err_buf.substr(0u, elen) : "Plugin material node codegen failed"));
            }

            scene::CustomMaterialNodeEvalOutput out{};
            out.glsl_statements = stmt_buf.substr(0u, safe_cstr_len(stmt_buf.data(), stmt_buf.size()));
            out.glsl_expr = expr_buf.substr(0u, safe_cstr_len(expr_buf.data(), expr_buf.size()));
            out.output_type = (out_pin_type == STRATUM_PLUGIN_MAT_PIN_FLOAT)
                ? scene::MaterialPinType::Float
                : scene::MaterialPinType::Vec3;
            out.cpu_rgb = Float3{mctx.out_cpu_rgb[0], mctx.out_cpu_rgb[1], mctx.out_cpu_rgb[2]};
            out.cpu_scalar = out_scalar;
            return out;
        });
    if (!ok) {
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    plugin->material_node_types.push_back(tname);
    return STRATUM_PLUGIN_OK;
}

int32_t PluginManager::host_register_upscaler_provider(StratumPluginContext* ctx,
                                                       const StratumPluginUpscalerProviderDesc* desc) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !desc || !desc->name || desc->name[0] == '\0' ||
        !desc->init || !desc->evaluate || !desc->shutdown) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* mgr = ctx->manager;
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    if (!plugin->in_on_load) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (mgr->has_upscaler_provider(desc->name)) {
        return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
    }
    for (const auto& u : plugin->upscaler_providers) {
        if (u.name == desc->name) {
            return STRATUM_PLUGIN_ERR_ALREADY_EXISTS;
        }
    }

    RegisteredUpscalerProviderInfo info{};
    info.plugin_name = plugin->name;
    info.name = desc->name;
    info.priority = desc->priority;
    info.is_supported = desc->is_supported;
    info.init = desc->init;
    info.evaluate = desc->evaluate;
    info.shutdown = desc->shutdown;
    info.user_data = desc->user_data;
    plugin->upscaler_providers.push_back(std::move(info));
    return STRATUM_PLUGIN_OK;
}

void PluginManager::host_log(StratumPluginContext* ctx,
                             uint32_t level,
                             const char* tag,
                             const char* message) {
    (void)ctx;
    try {
        const std::string_view t = (tag && tag[0] != '\0') ? std::string_view(tag) : std::string_view("Plugin");
        const std::string_view m = message ? std::string_view(message) : std::string_view{};
        switch (level) {
            case STRATUM_PLUGIN_LOG_DEBUG:
                core::log_trace(t, "{}", m);
                break;
            case STRATUM_PLUGIN_LOG_WARN:
                core::log_warn(t, "{}", m);
                break;
            case STRATUM_PLUGIN_LOG_ERROR:
                core::log_error(t, "{}", m);
                break;
            case STRATUM_PLUGIN_LOG_INFO:
            default:
                core::log_info(t, "{}", m);
                break;
        }
    } catch (...) {
    }
}

void* PluginManager::host_alloc(StratumPluginContext* ctx, size_t size, size_t align) {
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || size == 0u) {
        return nullptr;
    }
    if (align != 0u && (!std::has_single_bit(align) || align > kMaxPluginAllocAlign)) {
        return nullptr;
    }
    const size_t effective_align =
        (align == 0u) ? sizeof(void*) : std::max<size_t>(align, sizeof(void*));
    try {
        void* ptr = tracked_alloc(size, effective_align, MemoryTag::Plugin);
        if (ptr) {
            auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
            {
                std::lock_guard<std::mutex> lock(plugin->alloc_mutex);
                plugin->active_allocs.emplace(ptr, size);
            }
            plugin->live_alloc_bytes.fetch_add(size, std::memory_order_relaxed);
            plugin->total_allocs.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return ptr;
    } catch (...) {
        return nullptr;
    }
}

void PluginManager::host_free(StratumPluginContext* ctx, void* ptr, size_t size) {
    (void)size;
    if (!ctx || !ctx->manager || !ctx->plugin_ptr || !ptr) {
        return;
    }
    auto* plugin = static_cast<LoadedPlugin*>(ctx->plugin_ptr);
    size_t actual_size = 0u;
    {
        std::lock_guard<std::mutex> lock(plugin->alloc_mutex);
        auto it = plugin->active_allocs.find(ptr);
        if (it == plugin->active_allocs.end()) {
            return; // Ignore unknown or double-freed pointer safely
        }
        actual_size = it->second;
        plugin->active_allocs.erase(it);
    }
    plugin->live_alloc_bytes.fetch_sub(actual_size, std::memory_order_relaxed);
    plugin->total_frees.fetch_add(1ULL, std::memory_order_relaxed);
    tracked_free(ptr, actual_size, MemoryTag::Plugin);
}

} // namespace stratum::plugin
