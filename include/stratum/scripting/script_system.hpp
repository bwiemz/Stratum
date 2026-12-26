#pragma once

#include "stratum/audio/audio_system.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/scripting/script_abi.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <cstdint>
#include <filesystem>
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

    // Inspection / telemetry
    [[nodiscard]] size_t module_count() const noexcept { return modules_.size(); }
    [[nodiscard]] size_t vm_script_count() const noexcept { return vm_scripts_.size(); }
    [[nodiscard]] size_t active_instance_count() const noexcept;
    [[nodiscard]] uint32_t module_reload_count(uint64_t script_id) const noexcept;
    [[nodiscard]] uint32_t script_reload_count(uint64_t script_id) const noexcept;
    [[nodiscard]] const ScriptModuleHost* get_module_host(uint64_t script_id) const noexcept;
    [[nodiscard]] const ScriptProgram* get_vm_program(uint64_t script_id) const noexcept;
    [[nodiscard]] uint64_t log_count() const noexcept { return host_ctx_.log_count; }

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
    };

    [[nodiscard]] Result<bool> capture_entity_script_state(const ecs::World& world,
                                                           ecs::Entity entity,
                                                           ScriptInstanceSnapshot& out) const;
    [[nodiscard]] Status restore_entity_script_state(ecs::World& world,
                                                     ecs::Entity entity,
                                                     const ScriptInstanceSnapshot& snap);

private:
    struct HostContext {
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

    std::unordered_map<uint64_t, std::unique_ptr<ScriptModuleHost>> modules_;
    std::unordered_map<uint64_t, VmScriptEntry> vm_scripts_;
    std::unordered_map<uint64_t, std::string> script_names_;

    ScriptingVector<VmInstanceSlot> vm_instances_;
    ScriptingVector<uint32_t> free_vm_indices_;
    ScriptingVector<PendingUpdateItem> update_scratch_;
};

} // namespace stratum::scripting
