#pragma once

#include "stratum/ai/behavior_tree.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/core/error.hpp"
#include "stratum/ecs/scheduler.hpp"
#include "stratum/plugin/plugin_abi.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::plugin {

struct RegisteredComponentInfo {
    std::string plugin_name;
    std::string name;
    uint32_t data_size = 0u;
    uint32_t data_align = 1u;
    std::string schema_json;
};

struct RegisteredPluginSystemInfo {
    std::string plugin_name;
    std::string name;
    ecs::SystemPhase phase = ecs::SystemPhase::FixedPrePhysics;
    StratumPluginPhase legacy_phase = STRATUM_PLUGIN_PHASE_FIXED_UPDATE;
    StratumPluginSystemFn fn = nullptr;
    void* user_data = nullptr;
    std::vector<ecs::ComponentId> read_components;
    std::vector<ecs::ComponentId> write_components;
    std::vector<ecs::ResourceId> read_resources;
    std::vector<ecs::ResourceId> write_resources;
    std::vector<std::pair<ecs::ComponentId, std::string>> component_labels;
    std::vector<std::pair<ecs::ResourceId, std::string>> resource_labels;
    std::vector<std::string> before;
    std::vector<std::string> after;
    bool main_thread_only = true;
    bool exclusive = true;
};

struct RegisteredCliCommandInfo {
    std::string plugin_name;
    std::string name;
    std::string help;
};

struct RegisteredEditorPanelInfo {
    std::string plugin_name;
    std::string title;
    StratumPluginEditorPanelFn draw_fn = nullptr;
    void* user_data = nullptr;
};

struct RegisteredMcpToolInfo {
    std::string plugin_name;
    std::string name;
    std::string description;
    scene::JsonValue input_schema;
};

struct RegisteredUpscalerProviderInfo {
    std::string plugin_name;
    std::string name;
    int32_t priority = 0;
    StratumPluginUpscalerIsSupportedFn is_supported = nullptr;
    StratumPluginUpscalerInitFn init = nullptr;
    StratumPluginUpscalerEvaluateFn evaluate = nullptr;
    StratumPluginUpscalerShutdownFn shutdown = nullptr;
    void* user_data = nullptr;
};

struct LoadedPluginInfo {
    std::string name;
    std::string version;
    std::filesystem::path source_path;
    uint32_t api_version = 0u;
    uint32_t reload_count = 0u;
    uint64_t live_alloc_bytes = 0ULL;
    size_t component_count = 0u;
    size_t system_count = 0u;
    size_t asset_importer_count = 0u;
    size_t cli_command_count = 0u;
    size_t editor_panel_count = 0u;
    size_t mcp_tool_count = 0u;
    size_t bt_node_count = 0u;
    size_t material_node_count = 0u;
    size_t upscaler_provider_count = 0u;
};

struct PluginStateBlob {
    std::string plugin_name;
    std::vector<uint8_t> data;
};

// Pure-CPU cross-platform PluginManager (ZERO SDL3/Vulkan dependencies).
// Uses core::os_load_library / os_get_symbol / os_unload_library with copy-to-temp
// hot-reload isolation, transactional rollback on failed on_load(), automatic cleanup
// of every registered hook on unload, and strict MemoryTag::Plugin allocation tracking.
class PluginManager {
public:
    PluginManager();
    ~PluginManager();

    PluginManager(const PluginManager&) = delete;
    PluginManager& operator=(const PluginManager&) = delete;

    // Loads a dynamic plugin library (.so/.dll/.dylib), validates api_version & descriptor,
    // executes on_load(), and rolls back all partial registrations cleanly on any failure.
    [[nodiscard]] Result<LoadedPluginInfo> load_plugin(const std::filesystem::path& library_path);

    // Unloads a loaded plugin by name: unregisters ALL components, systems, asset importers,
    // CLI commands, editor panels, MCP tools, BT leaves, and material nodes, invokes on_unload(),
    // closes the dynamic library handle, and deletes the temporary hot-reload copy.
    [[nodiscard]] Status unload_plugin(std::string_view plugin_name);

    // Hot-reloads a loaded plugin cleanly from its original path or `new_library_path`.
    [[nodiscard]] Result<LoadedPluginInfo> reload_plugin(
        std::string_view plugin_name,
        const std::filesystem::path& new_library_path = {});

    // Unloads all loaded plugins in reverse load order (LIFO).
    void unload_all() noexcept;

    // Deterministic system execution (FixedUpdate / VariableUpdate).
    void tick_systems(StratumPluginPhase phase,
                      float dt,
                      double sim_time,
                      uint64_t fixed_tick,
                      uint32_t entity_count,
                      void* runtime_opaque = nullptr);

    // Scheduled system inspection (Rank 12 ECS SystemScheduler integration).
    [[nodiscard]] std::vector<RegisteredPluginSystemInfo> registered_systems() const;
    [[nodiscard]] uint64_t systems_revision() const noexcept { return systems_revision_; }

    // Attach / detach Rank 22 BtLeafRegistry instances so plugin BT leaves sync automatically.
    void attach_bt_registry(ai::BtLeafRegistry* registry);
    void detach_bt_registry(ai::BtLeafRegistry* registry) noexcept;

    // CLI subcommand inspection & invocation.
    [[nodiscard]] bool has_cli_command(std::string_view name) const noexcept;
    [[nodiscard]] std::vector<RegisteredCliCommandInfo> cli_commands() const;
    [[nodiscard]] Result<int32_t> run_cli_command(std::string_view name,
                                                  const std::vector<std::string>& args,
                                                  std::string* out_stdout = nullptr,
                                                  std::string* out_stderr = nullptr) const;

    // MCP tool inspection & invocation (wired into Rank 10 AuthoringSession / McpServer).
    [[nodiscard]] bool has_mcp_tool(std::string_view name) const noexcept;
    [[nodiscard]] std::vector<RegisteredMcpToolInfo> mcp_tools() const;
    [[nodiscard]] Result<scene::JsonValue> call_mcp_tool(std::string_view name,
                                                         const scene::JsonValue& args) const;

    // Editor panel inspection & rendering shim.
    [[nodiscard]] std::vector<RegisteredEditorPanelInfo> editor_panels() const;

    // Component inspection.
    [[nodiscard]] bool has_component(std::string_view name) const noexcept;
    [[nodiscard]] std::vector<RegisteredComponentInfo> registered_components() const;

    // External temporal upscaler providers (Rank 30 — sorted by descending priority).
    [[nodiscard]] bool has_upscaler_provider(std::string_view name) const noexcept;
    [[nodiscard]] std::vector<RegisteredUpscalerProviderInfo> upscaler_providers() const;

    // Deterministic plugin state hooks (sorted canonically by plugin name).
    [[nodiscard]] bool has_state_hash_hooks() const noexcept;
    void reset_all_plugin_states() noexcept;
    [[nodiscard]] uint64_t compute_plugins_state_hash() const noexcept;
    [[nodiscard]] Result<std::vector<PluginStateBlob>> capture_plugin_states() const;
    [[nodiscard]] Status restore_plugin_states(const std::vector<PluginStateBlob>& blobs);

    // Query loaded plugins.
    [[nodiscard]] size_t plugin_count() const noexcept;
    [[nodiscard]] bool is_loaded(std::string_view plugin_name) const noexcept;
    [[nodiscard]] std::optional<LoadedPluginInfo> find_plugin(std::string_view plugin_name) const;
    [[nodiscard]] std::vector<LoadedPluginInfo> loaded_plugins() const;

private:
    struct LoadedPlugin;
    struct StagedLibrary;

    [[nodiscard]] Result<StagedLibrary> open_and_validate_library(
        const std::filesystem::path& library_path,
        std::optional<std::string_view> expected_name,
        bool reject_duplicate_loaded) const;
    [[nodiscard]] Result<LoadedPluginInfo> activate_staged_library(
        StagedLibrary&& staged,
        uint32_t reload_count,
        const std::filesystem::path& override_source_path = {});
    void unregister_plugin_hooks(LoadedPlugin& plugin) noexcept;
    void destroy_plugin_instance(LoadedPlugin& plugin, bool call_on_unload) noexcept;
    [[nodiscard]] LoadedPluginInfo summarize(const LoadedPlugin& plugin) const;
    void sync_plugin_bt_leaves_to_registry(const LoadedPlugin& plugin, ai::BtLeafRegistry& reg) const;

    // Host vtable trampolines (extern "C" compatible static functions)
    static int32_t host_register_component(StratumPluginContext* ctx, const StratumPluginComponentDesc* desc);
    static int32_t host_register_component_properties(StratumPluginContext* ctx,
                                                      const StratumPluginComponentReflectionDesc* desc);
    static int32_t host_register_system(StratumPluginContext* ctx,
                                        const char* name,
                                        uint32_t phase,
                                        StratumPluginSystemFn fn,
                                        void* user_data);
    static int32_t host_register_scheduled_system(StratumPluginContext* ctx,
                                                  const StratumPluginSystemScheduleDesc* desc);
    static int32_t host_register_asset_importer(StratumPluginContext* ctx,
                                                const char* extension,
                                                StratumPluginAssetImportFn fn,
                                                void* user_data);
    static int32_t host_register_cli_command(StratumPluginContext* ctx,
                                             const char* name,
                                             const char* help,
                                             StratumPluginCliCommandFn fn,
                                             void* user_data);
    static int32_t host_register_editor_panel(StratumPluginContext* ctx,
                                              const char* title,
                                              StratumPluginEditorPanelFn draw_fn,
                                              void* user_data);
    static int32_t host_register_mcp_tool(StratumPluginContext* ctx,
                                          const char* name,
                                          const char* description,
                                          const char* input_schema_json,
                                          StratumPluginMcpToolFn call_fn,
                                          void* user_data);
    static int32_t host_register_bt_node(StratumPluginContext* ctx,
                                         const char* type_name,
                                         StratumPluginBtLeafFn tick_fn,
                                         void* user_data);
    static int32_t host_register_material_node(StratumPluginContext* ctx,
                                               const char* type_name,
                                               StratumPluginMaterialNodeFn codegen_fn,
                                               void* user_data);
    static int32_t host_register_upscaler_provider(StratumPluginContext* ctx,
                                                   const StratumPluginUpscalerProviderDesc* desc);
    static int32_t host_register_state_hooks(StratumPluginContext* ctx,
                                             const StratumPluginStateHooksDesc* desc);
    static void host_log(StratumPluginContext* ctx, uint32_t level, const char* tag, const char* message);
    static void* host_alloc(StratumPluginContext* ctx, size_t size, size_t align);
    static void host_free(StratumPluginContext* ctx, void* ptr, size_t size);

    StratumPluginHost host_vtable_{};
    std::vector<std::unique_ptr<LoadedPlugin>> plugins_;
    std::vector<ai::BtLeafRegistry*> attached_bt_registries_;
    uint64_t systems_revision_ = 1ULL;
};

} // namespace stratum::plugin
