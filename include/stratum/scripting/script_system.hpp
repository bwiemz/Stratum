#pragma once

#include "stratum/audio/audio_system.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/scripting/blueprint_debugger.hpp"
#include "stratum/scripting/script_abi.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace stratum::scripting {

class ScriptSystem {
public:
    ScriptSystem();
    ~ScriptSystem();

    ScriptSystem(const ScriptSystem&) = delete;
    ScriptSystem& operator=(const ScriptSystem&) = delete;
    ScriptSystem(ScriptSystem&&) = delete;
    ScriptSystem& operator=(ScriptSystem&&) = delete;

    [[nodiscard]] static uint64_t compute_script_id(std::string_view name) noexcept {
        return fnv1a_64(name);
    }

    // Native C++23 module management
    [[nodiscard]] Result<uint64_t> load_module(std::string_view name,
                                               const std::filesystem::path& so_path);
    [[nodiscard]] Result<uint64_t> load_module(const std::filesystem::path& so_path);

    [[nodiscard]] Result<uint64_t> register_module(std::string_view name,
                                                   const StratumScriptModuleDesc* desc);
    [[nodiscard]] Result<uint64_t> register_module(std::string_view name,
                                                   const std::filesystem::path& so_path);

    [[nodiscard]] Status reload_module(uint64_t script_id);
    [[nodiscard]] Status reload_module(uint64_t script_id,
                                       const std::filesystem::path& new_so_path);
    void unload_module(uint64_t script_id) noexcept;

    // Fast .stscript / JSON VM script management
    [[nodiscard]] Result<uint64_t> load_script(std::string_view name,
                                               std::string_view source_text);
    [[nodiscard]] Result<uint64_t> load_script_file(std::string_view name,
                                                    const std::filesystem::path& path);
    [[nodiscard]] Result<uint64_t> register_script(std::string_view name,
                                                   ScriptProgram program,
                                                   const std::filesystem::path& file_path = {});
    [[nodiscard]] Status reload_script(uint64_t script_id,
                                       std::string_view new_source_text);
    [[nodiscard]] Status reload_script_file(uint64_t script_id,
                                            const std::filesystem::path& path);
    void unload_script(uint64_t script_id) noexcept;

    // Entity binding
    [[nodiscard]] Status bind_entity(ecs::World& world, ecs::Entity entity, uint64_t script_id);
    void unbind_entity(ecs::World& world, ecs::Entity entity) noexcept;

    // Reclaims orphaned VM and native module instances whose ECS entity died, lost
    // ScriptComponent, or switched script_id/instance_handle.
    void cleanup_orphaned_instances(ecs::World& world) noexcept;

    // Destroys all live native module and VM instances while keeping registered modules,
    // VM programs, names, hooks, and debugger bindings intact (for transactional rollback).
    void destroy_all_instances() noexcept;

    // Unloads any native module or VM script not in `keep_ids` that has zero live instances.
    void prune_unused_scripts(std::span<const uint64_t> keep_ids) noexcept;

    // Executes all enabled ScriptComponent instances (both native modules and .stscript VMs).
    // `audio` may be nullptr for audio-less/headless callers.
    void update(ecs::World& world,
                physics::PhysicsWorld& physics,
                const platform::InputSystem& input,
                audio::AudioSystem* audio,
                float dt);

    void update(ecs::World& world,
                physics::PhysicsWorld& physics,
                const platform::InputSystem& input,
                float dt);

    // Polls all loaded native modules and file-backed .stscript programs for changes.
    // Returns the number of modules/scripts reloaded.
    [[nodiscard]] Result<uint32_t> poll_hot_reload();

    void clear() noexcept;

    void set_rng_seed(uint64_t seed) noexcept {
        rng_seed_ = seed;
        rng_state_ = (seed != 0ULL) ? (seed ^ 0x9E3779B97F4A7C15ULL) : 0x853C49E6748FEA9BULL;
    }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return rng_seed_; }
    [[nodiscard]] uint64_t rng_state() const noexcept { return rng_state_; }
    void restore_rng_state(uint64_t seed, uint64_t state) noexcept {
        rng_seed_ = seed;
        rng_state_ = state;
    }

    // Inspection / telemetry
    [[nodiscard]] size_t module_count() const noexcept { return modules_.size(); }
    [[nodiscard]] size_t vm_script_count() const noexcept { return vm_scripts_.size(); }
    [[nodiscard]] size_t active_instance_count() const noexcept;
    [[nodiscard]] uint32_t module_reload_count(uint64_t script_id) const noexcept;
    [[nodiscard]] uint32_t script_reload_count(uint64_t script_id) const noexcept;
    [[nodiscard]] const ScriptModuleHost* get_module_host(uint64_t script_id) const noexcept;
    [[nodiscard]] const ScriptProgram* get_vm_program(uint64_t script_id) const noexcept;
    [[nodiscard]] const ScriptVmInstance* get_entity_vm_instance(const ecs::World& world,
                                                                 ecs::Entity entity) const noexcept;
    [[nodiscard]] uint64_t log_count() const noexcept { return host_ctx_.log_count; }

    // Rank 34 Visual Blueprint Debugger & Gameplay Event Hooks
    void set_debugger(BlueprintDebugger* debugger) noexcept { debugger_ = debugger; }
    [[nodiscard]] BlueprintDebugger* debugger() noexcept { return debugger_; }

    struct BlueprintRuntimeHooks {
        std::function<bool(ecs::Entity target, std::string_view target_name, uint32_t count)> on_particle_burst;
        std::function<bool(ecs::Entity target, std::string_view param_name, uint8_t param_type, float value)> on_set_anim_param;
        std::function<ecs::Entity(std::string_view prefab_uri, Float3 pos)> on_spawn_prefab;
        std::function<void(ecs::Entity source, std::string_view event_name, float value, std::string_view payload)> on_custom_event;
    };

    void set_blueprint_hooks(BlueprintRuntimeHooks hooks) noexcept { bp_hooks_ = std::move(hooks); }

    void dispatch_trigger_enter(ecs::World& world,
                                physics::PhysicsWorld& physics,
                                const platform::InputSystem& input,
                                audio::AudioSystem* audio,
                                ecs::Entity self,
                                ecs::Entity other,
                                float dt = 1.0f / 60.0f);

    void dispatch_collision(ecs::World& world,
                            physics::PhysicsWorld& physics,
                            const platform::InputSystem& input,
                            audio::AudioSystem* audio,
                            ecs::Entity self,
                            ecs::Entity other,
                            float impulse,
                            float dt = 1.0f / 60.0f);

    void dispatch_custom_event(ecs::World& world,
                               physics::PhysicsWorld& physics,
                               const platform::InputSystem& input,
                               audio::AudioSystem* audio,
                               std::string_view event_name,
                               float value = 0.0f,
                               std::string_view payload = {},
                               float dt = 1.0f / 60.0f);

    // Continues or steps a paused VM instance under BlueprintDebugger.
    void continue_paused_instances(ecs::World& world,
                                   physics::PhysicsWorld& physics,
                                   const platform::InputSystem& input,
                                   audio::AudioSystem* audio,
                                   float dt);

    [[nodiscard]] std::vector<BlueprintWatchEntry> inspect_entity_variables(
        const ecs::World& world,
        ecs::Entity entity) const;

    // Rank 19 Save-Game state snapshot & restoration (VM variables/registers + native .so buffers).
    struct VmVarSnapshot {
        uint64_t name_hash = 0;
        uint16_t reg_idx = 0;
        float value = 0.0f;
    };

    struct ScriptInstanceSnapshot {
        uint64_t script_id = 0;
        std::string script_uri;
        bool is_native_module = false;
        bool enabled = true;
        bool vm_initialized = false;
        std::vector<VmVarSnapshot> vm_vars;
        std::vector<float> vm_registers;
        std::vector<uint8_t> native_state;
        // Full Rank 2 lossless VM state: entity/string registers, dynamic string slots,
        // last event payload, and Blueprint debugger pause state.
        bool has_extended_vm_state = false;
        std::array<uint64_t, ScriptVmInstance::kMaxEntityRegs> entity_regs{};
        std::array<uint32_t, ScriptVmInstance::kMaxStringRegs> string_regs{};
        std::vector<std::string> dynamic_strings;
        uint64_t last_event_entity = STRATUM_SCRIPT_NULL_ENTITY;
        float last_event_float = 0.0f;
        uint32_t last_event_str_idx = UINT32_MAX;
        uint32_t paused_pc = UINT32_MAX;
        uint32_t paused_node_id = 0u;
        bool is_paused = false;
    };

    struct PendingCustomEventSnapshot {
        uint64_t source_entity = STRATUM_SCRIPT_NULL_ENTITY;
        std::string event_name;
        float value = 0.0f;
        std::string payload;
    };

    [[nodiscard]] std::vector<PendingCustomEventSnapshot> capture_pending_custom_events() const;
    void restore_pending_custom_events(std::span<const PendingCustomEventSnapshot> events);

    [[nodiscard]] Result<bool> capture_entity_script_state(const ecs::World& world,
                                                           ecs::Entity entity,
                                                           ScriptInstanceSnapshot& out) const;
    [[nodiscard]] Status restore_entity_script_state(ecs::World& world,
                                                     ecs::Entity entity,
                                                     const ScriptInstanceSnapshot& snap);

    // Deterministic FNV-1a state hash across all active VM scripts, Blueprint variables/timers/
    // DoOnce/Gate registers, entity/string registers, pending custom events, and native module states.
    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

private:
    struct QueuedCustomEvent {
        uint64_t source_entity = STRATUM_SCRIPT_NULL_ENTITY;
        std::string event_name;
        float value = 0.0f;
        std::string payload;
    };

    struct HostContext {
        ScriptSystem* self = nullptr;
        ecs::World* world = nullptr;
        physics::PhysicsWorld* physics = nullptr;
        const platform::InputSystem* input = nullptr;
        audio::AudioSystem* audio = nullptr;
        uint64_t log_count = 0;
    };

    struct VmInstanceSlot {
        ScriptVmInstance vm_inst{};
        uint64_t script_id = 0;
        uint64_t entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
        uint32_t generation = 1;
        bool alive = false;
    };

    struct VmScriptEntry {
        ScriptProgram program;
        std::filesystem::path file_path;
        std::filesystem::file_time_type last_mtime{};
        uint32_t reload_count = 0;
    };

    struct PendingUpdateItem {
        ecs::Entity entity = ecs::Entity::null();
        uint64_t script_id = 0;
        uint32_t instance_handle = UINT32_MAX;
    };

    static constexpr uint32_t kVmIndexBits = 20u;
    static constexpr uint32_t kVmIndexMask = (1u << kVmIndexBits) - 1u;

    [[nodiscard]] static uint32_t pack_vm_handle(uint32_t idx, uint32_t gen) noexcept {
        return (gen << kVmIndexBits) | (idx & kVmIndexMask);
    }

    [[nodiscard]] int32_t resolve_vm_index(uint32_t handle) const noexcept;
    [[nodiscard]] Result<uint32_t> create_vm_instance(uint64_t script_id, uint64_t entity_packed);
    void destroy_vm_instance(uint32_t handle) noexcept;

    HostContext host_ctx_{};
    StratumScriptHostApi host_api_{};
    ScriptVmExtApi vm_ext_api_{};
    BlueprintDebugger* debugger_ = nullptr;
    BlueprintRuntimeHooks bp_hooks_{};
    std::vector<QueuedCustomEvent> pending_custom_events_;

    std::unordered_map<uint64_t, std::unique_ptr<ScriptModuleHost>> modules_;
    std::unordered_map<uint64_t, VmScriptEntry> vm_scripts_;
    std::unordered_map<uint64_t, std::string> script_names_;

    ScriptingVector<VmInstanceSlot> vm_instances_;
    ScriptingVector<uint32_t> free_vm_indices_;
    ScriptingVector<PendingUpdateItem> update_scratch_;
    uint64_t rng_seed_ = 0ULL;
    uint64_t rng_state_ = 0x853C49E6748FEA9BULL;
};

} // namespace stratum::scripting
