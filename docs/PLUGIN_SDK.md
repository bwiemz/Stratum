# Stratum Plugin & Extension SDK (`STRATUM_PLUGIN_API_VERSION = 1`)

Stratum provides a versioned, ABI-stable C/C++23 Plugin SDK so external shared libraries (`.so` on Linux, `.dll` on Windows, `.dylib` on macOS) can extend the engine, editor, CLI, asset pipeline, material compiler, AI behavior trees, and MCP server **without linking any engine static archives**.

## Architecture & ABI Contract

External plugins include only a single header-only ABI surface:

```cpp
#include "stratum/plugin/plugin_abi.hpp"
```

Every plugin exports one `extern "C"` descriptor entry point:

```cpp
extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kDescriptor;
}
```

Where `StratumPluginDesc` declares:
- `api_version`: must equal `STRATUM_PLUGIN_API_VERSION` (`1u`). Mismatched versions are rejected cleanly before `on_load` is called.
- `name` & `version`: non-empty UTF-8 plugin name and semantic version.
- `on_load(const StratumPluginHost* host, StratumPluginContext* ctx)`: registers plugin hooks and returns `STRATUM_PLUGIN_OK` (`0`) on success. If `on_load` returns any non-zero status, `PluginManager` **transactionally rolls back every partial registration** made during `on_load` and unloads the library.
- `on_unload(StratumPluginContext* ctx)`: releases all plugin resources allocated via `host->alloc`.

## Host VTable Extension Points (`StratumPluginHost`)

| Hook | Subsystem Integrated | Unload Guarantee |
|---|---|---|
| `register_component` | Plugin ECS component metadata & JSON schema | Auto-removed on unload |
| `register_system` | `EngineRuntime::step_frame` (`FixedUpdate` / `VariableUpdate`) | Auto-removed before `on_unload` |
| `register_asset_importer` | `AssetDatabase::scan` (`AssetType::Custom`) & `AssetCooker` | Auto-unregistered from global importer registry |
| `register_cli_command` | `stratum --plugin <lib> <cmd> [args...]` | Auto-removed on unload |
| `register_editor_panel` | `EditorApp` `UiCanvas` overlay via `StratumPluginUiDrawApi` | Auto-removed before `on_unload` |
| `register_mcp_tool` | Rank 10 `AuthoringSession` & `stratum mcp` (`tools/list`, `tools/call`) | Auto-removed on unload |
| `register_bt_node` | Rank 22 `BtLeafRegistry` (`CustomLeaf` nodes in `.stbt`) | Auto-unregistered from all attached `AiSystem` registries |
| `register_material_node` | Rank 20 `MaterialGraph` (`kind: Custom` GLSL + CPU baker) | Auto-unregistered from global material node registry |
| `log`, `alloc`, `free` | Engine logger & `MemoryTracker` (`MemoryTag::Plugin`) | Enforces `MemoryTracker::total_live_bytes() == 0` |

## Memory Ownership & Hot-Reload Safety

1. **Tracked Allocations**: Allocate long-lived plugin state through `host->alloc(ctx, size, align)` and release it with `host->free(ctx, ptr, size)` in `on_unload`. Every byte is tracked under `MemoryTag::Plugin` so Stratum's leak invariant (`MemoryTracker::total_live_bytes() == 0`) covers plugin code too.
2. **Copy-to-Temp Hot-Reload**: `PluginManager::load_plugin(path)` copies the shared library to a unique temporary file before calling `dlopen` / `LoadLibraryW`, allowing `PluginManager::reload_plugin(name, optional_new_path)` to overwrite and reload updated binaries safely on both Linux and Windows.
3. **Zero Dangling Callbacks**: `PluginManager::unload_plugin(name)` unregisters all hooks across every subsystem before invoking `on_unload`, closing the dynamic library handle, and deleting the temporary copy.

## Scaffolding a New Plugin

Generate a standalone C++23 plugin project linking only `Stratum::PluginAPI`:

```bash
stratum plugin new my_gameplay_ext --dir ./plugins
cmake -S ./plugins/my_gameplay_ext -B ./plugins/my_gameplay_ext/build -DSTRATUM_INCLUDE_DIR=/path/to/Stratum/include
cmake --build ./plugins/my_gameplay_ext/build
```

You can also configure against an existing Stratum build tree via `-DStratum_DIR=/path/to/Stratum/build`.

## Running Plugins from CLI, MCP, Editor & Demo

```bash
# Run a plugin-registered CLI subcommand
stratum --plugin ./libsample_plugin.so sample-ping hello

# Serve built-in + plugin MCP tools over stdio JSON-RPC 2.0
stratum mcp --plugin ./libsample_plugin.so --scene scenes/citadel.stscene

# Invoke a plugin MCP tool directly
stratum tool plugin.status --plugin ./libsample_plugin.so --args '{"echo":"citadel"}'

# Load a plugin into EngineRuntime or EditorApp
stratum run scenes/citadel.stscene --plugin ./libsample_plugin.so --headless --frames 60
stratum editor scenes/citadel.stscene --plugin ./libsample_plugin.so --headless --frames 10
```

## Reference Sample

See `samples/sample_plugin/sample_plugin.cpp` for a complete reference plugin exercising all extension points (`CitadelPluginBeacon`, `sample_fixed_pulse`, `sample_var_pulse`, `PluginPatrolPulse`, `PluginPulseTint`, `.stcustom` importer, `sample-ping`, `plugin.status`, and `Sample Plugin` editor panel), dynamically loaded live inside `samples/stratum_demo/` (toggleable via `--no-plugin`).
