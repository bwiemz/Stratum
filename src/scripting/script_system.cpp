#include "stratum/scripting/script_system.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/log.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <system_error>
#include <vector>

namespace stratum::scripting {

namespace {

[[nodiscard]] ecs::Entity unpack_entity(uint64_t packed) noexcept {
    if (packed == STRATUM_SCRIPT_NULL_ENTITY) {
        return ecs::Entity::null();
    }
    return ecs::Entity{
        static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
        static_cast<uint32_t>(packed >> 32)
    };
}

[[nodiscard]] bool eq_ci_no_underscore(std::string_view a, std::string_view b) noexcept {
    size_t ia = 0;
    size_t ib = 0;
    while (true) {
        while (ia < a.size() && a[ia] == '_') ++ia;
        while (ib < b.size() && b[ib] == '_') ++ib;
        if (ia == a.size() || ib == b.size()) {
            return ia == a.size() && ib == b.size();
        }
        const unsigned char ca = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(a[ia])));
        const unsigned char cb = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(b[ib])));
        if (ca != cb) {
            return false;
        }
        ++ia;
        ++ib;
    }
}

[[nodiscard]] std::optional<platform::ActionId> parse_action_id(const char* name) noexcept {
    if (!name) return std::nullopt;
    const std::string_view sv(name);
    using platform::ActionId;
    if (eq_ci_no_underscore(sv, "MoveForward"))  return ActionId::MoveForward;
    if (eq_ci_no_underscore(sv, "MoveBackward")) return ActionId::MoveBackward;
    if (eq_ci_no_underscore(sv, "MoveLeft"))     return ActionId::MoveLeft;
    if (eq_ci_no_underscore(sv, "MoveRight"))    return ActionId::MoveRight;
    if (eq_ci_no_underscore(sv, "Jump"))         return ActionId::Jump;
    if (eq_ci_no_underscore(sv, "Fire"))         return ActionId::Fire;
    if (eq_ci_no_underscore(sv, "Boost"))        return ActionId::Boost;
    if (eq_ci_no_underscore(sv, "Quit"))         return ActionId::Quit;
    if (eq_ci_no_underscore(sv, "Custom0"))      return ActionId::Custom0;
    if (eq_ci_no_underscore(sv, "Custom1"))      return ActionId::Custom1;
    return std::nullopt;
}

[[nodiscard]] std::optional<platform::AxisId> parse_axis_id(const char* name) noexcept {
    if (!name) return std::nullopt;
    const std::string_view sv(name);
    using platform::AxisId;
    if (eq_ci_no_underscore(sv, "MoveX")) return AxisId::MoveX;
    if (eq_ci_no_underscore(sv, "MoveY")) return AxisId::MoveY;
    if (eq_ci_no_underscore(sv, "LookX")) return AxisId::LookX;
    if (eq_ci_no_underscore(sv, "LookY")) return AxisId::LookY;
    if (eq_ci_no_underscore(sv, "Zoom"))  return AxisId::Zoom;
    return std::nullopt;
}

} // namespace

// --- ScriptSystem ---

ScriptSystem::ScriptSystem() {
    host_ctx_.self = this;
    host_api_.abi_version = STRATUM_SCRIPT_ABI_VERSION;
    host_api_.reserved = 0;

    host_api_.entity_find = [](void* ctx, const char* name) -> uint64_t {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world || !name) {
            return STRATUM_SCRIPT_NULL_ENTITY;
        }
        uint64_t found = STRATUM_SCRIPT_NULL_ENTITY;
        const std::string_view target(name);
        c->world->each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
            if (found == STRATUM_SCRIPT_NULL_ENTITY && nc.view() == target) {
                found = e.packed();
            }
        });
        return found;
    };

    host_api_.entity_create = [](void* ctx, const char* name) -> uint64_t {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world) {
            return STRATUM_SCRIPT_NULL_ENTITY;
        }
        ecs::Entity e = c->world->create_entity();
        c->world->add_component<ecs::TransformComponent>(e);
        if (name && name[0] != '\0') {
            ecs::NameComponent nc{};
            nc.set_name(name);
            c->world->add_component<ecs::NameComponent>(e, nc);
        }
        return e.packed();
    };

    host_api_.entity_destroy = [](void* ctx, uint64_t entity_id) {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world) {
            return;
        }
        const ecs::Entity e = unpack_entity(entity_id);
        if (!c->world->is_alive(e)) {
            return;
        }
        if (auto* rb = c->world->get<ecs::RigidBodyDescComponent>(e)) {
            if (c->physics && c->physics->is_valid_body(rb->body_handle)) {
                c->physics->destroy_body(rb->body_handle);
                rb->body_handle = UINT32_MAX;
            }
        }
        c->world->destroy_entity(e);
    };

    host_api_.get_position = [](void* ctx, uint64_t entity_id, StratumVec3* out_pos) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world || !out_pos) {
            return false;
        }
        const ecs::Entity e = unpack_entity(entity_id);
        if (!c->world->is_alive(e)) {
            return false;
        }
        if (const auto* tf = c->world->get<ecs::TransformComponent>(e)) {
            *out_pos = StratumVec3{tf->position.x, tf->position.y, tf->position.z};
            return true;
        }
        if (const auto* rb = c->world->get<ecs::RigidBodyDescComponent>(e)) {
            if (c->physics && c->physics->is_valid_body(rb->body_handle)) {
                const Vec3 p = c->physics->body_position(rb->body_handle);
                *out_pos = StratumVec3{p.x, p.y, p.z};
                return true;
            }
        }
        return false;
    };

    host_api_.set_position = [](void* ctx, uint64_t entity_id, StratumVec3 pos) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world) {
            return false;
        }
        const ecs::Entity e = unpack_entity(entity_id);
        if (!c->world->is_alive(e)) {
            return false;
        }
        bool updated = false;
        if (auto* tf = c->world->get<ecs::TransformComponent>(e)) {
            tf->position = Float3{pos.x, pos.y, pos.z};
            tf->dirty = true;
            updated = true;
        }
        if (const auto* rb = c->world->get<ecs::RigidBodyDescComponent>(e)) {
            if (c->physics && c->physics->is_valid_body(rb->body_handle)) {
                c->physics->set_body_transform(
                    rb->body_handle,
                    Vec3(pos.x, pos.y, pos.z),
                    c->physics->body_rotation(rb->body_handle));
                updated = true;
            }
        }
        return updated;
    };

    host_api_.apply_impulse = [](void* ctx, uint64_t entity_id, StratumVec3 impulse) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world) {
            return false;
        }
        const ecs::Entity e = unpack_entity(entity_id);
        if (!c->world->is_alive(e)) {
            return false;
        }
        auto* rb = c->world->get<ecs::RigidBodyDescComponent>(e);
        if (!rb) {
            return false;
        }
        if (c->physics && c->physics->is_valid_body(rb->body_handle)) {
            c->physics->apply_impulse(rb->body_handle, Vec3(impulse.x, impulse.y, impulse.z));
            rb->linear_velocity = c->physics->body_linear_velocity(rb->body_handle).to_float3();
            return true;
        }
        if (rb->type == ecs::BodyType::Dynamic && rb->mass > 0.0f) {
            const float inv_m = 1.0f / rb->mass;
            rb->linear_velocity.x += impulse.x * inv_m;
            rb->linear_velocity.y += impulse.y * inv_m;
            rb->linear_velocity.z += impulse.z * inv_m;
            return true;
        }
        return false;
    };

    host_api_.get_velocity = [](void* ctx, uint64_t entity_id, StratumVec3* out_vel) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world || !out_vel) {
            return false;
        }
        const ecs::Entity e = unpack_entity(entity_id);
        if (!c->world->is_alive(e)) {
            return false;
        }
        const auto* rb = c->world->get<ecs::RigidBodyDescComponent>(e);
        if (!rb) {
            return false;
        }
        if (c->physics && c->physics->is_valid_body(rb->body_handle)) {
            const Vec3 v = c->physics->body_linear_velocity(rb->body_handle);
            *out_vel = StratumVec3{v.x, v.y, v.z};
            return true;
        }
        *out_vel = StratumVec3{rb->linear_velocity.x, rb->linear_velocity.y, rb->linear_velocity.z};
        return true;
    };

    host_api_.is_action_pressed = [](void* ctx, const char* action_name) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->input) {
            return false;
        }
        const auto act = parse_action_id(action_name);
        return act ? c->input->is_pressed(*act) : false;
    };

    host_api_.just_action_pressed = [](void* ctx, const char* action_name) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->input) {
            return false;
        }
        const auto act = parse_action_id(action_name);
        return act ? c->input->just_pressed(*act) : false;
    };

    host_api_.get_axis = [](void* ctx, const char* axis_name) -> float {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->input) {
            return 0.0f;
        }
        const auto ax = parse_axis_id(axis_name);
        return ax ? c->input->axis(*ax) : 0.0f;
    };

    host_api_.play_audio = [](void* ctx, const char* clip_uri, float volume, float pitch,
                              bool spatial, StratumVec3 pos) -> uint32_t {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->audio || !c->audio->is_initialized() || !clip_uri || clip_uri[0] == '\0') {
            return audio::kInvalidVoice;
        }
        auto clip_id = c->audio->find_clip_id(clip_uri);
        if (!clip_id) {
            auto loaded = c->audio->load_clip(clip_uri);
            if (!loaded) {
                return audio::kInvalidVoice;
            }
            clip_id = *loaded;
        }
        return c->audio->play_clip(
            *clip_id, volume, pitch, false, spatial, Vec3(pos.x, pos.y, pos.z));
    };

    host_api_.log_info = [](void* ctx, const char* message) {
        auto* c = static_cast<HostContext*>(ctx);
        if (c) {
            ++c->log_count;
        }
        if (message) {
            stratum::log_info("Scripting", "{}", message);
        }
    };

    vm_ext_api_.set_velocity = [](void* ctx, uint64_t entity_id, StratumVec3 vel) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world) {
            return false;
        }
        const ecs::Entity e = unpack_entity(entity_id);
        if (!c->world->is_alive(e)) {
            return false;
        }
        auto* rb = c->world->get<ecs::RigidBodyDescComponent>(e);
        if (!rb || rb->type == ecs::BodyType::Static) {
            return false;
        }
        rb->linear_velocity = Float3{vel.x, vel.y, vel.z};
        if (c->physics && c->physics->is_valid_body(rb->body_handle)) {
            c->physics->set_linear_velocity(rb->body_handle, Vec3(vel.x, vel.y, vel.z));
        }
        return true;
    };

    vm_ext_api_.add_velocity = [](void* ctx, uint64_t entity_id, StratumVec3 dv) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->world) {
            return false;
        }
        const ecs::Entity e = unpack_entity(entity_id);
        if (!c->world->is_alive(e)) {
            return false;
        }
        auto* rb = c->world->get<ecs::RigidBodyDescComponent>(e);
        if (!rb || rb->type == ecs::BodyType::Static) {
            return false;
        }
        if (c->physics && c->physics->is_valid_body(rb->body_handle)) {
            const Vec3 next_v = c->physics->body_linear_velocity(rb->body_handle) +
                                Vec3(dv.x, dv.y, dv.z);
            c->physics->set_linear_velocity(rb->body_handle, next_v);
            rb->linear_velocity = next_v.to_float3();
        } else {
            rb->linear_velocity.x += dv.x;
            rb->linear_velocity.y += dv.y;
            rb->linear_velocity.z += dv.z;
        }
        return true;
    };

    vm_ext_api_.raycast = [](void* ctx, StratumVec3 origin, StratumVec3 dir, float max_dist,
                             StratumVec3* out_point, StratumVec3* out_normal, float* out_dist,
                             uint64_t* out_entity) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->physics) {
            return false;
        }
        const physics::RaycastHit hit = c->physics->raycast(
            Vec3(origin.x, origin.y, origin.z),
            Vec3(dir.x, dir.y, dir.z),
            max_dist);
        if (!hit.hit) {
            return false;
        }
        if (out_point) *out_point = StratumVec3{hit.point.x, hit.point.y, hit.point.z};
        if (out_normal) *out_normal = StratumVec3{hit.normal.x, hit.normal.y, hit.normal.z};
        if (out_dist) *out_dist = hit.distance;
        if (out_entity) *out_entity = hit.entity.is_valid() ? hit.entity.packed() : STRATUM_SCRIPT_NULL_ENTITY;
        return true;
    };

    vm_ext_api_.trigger_particle_burst = [](void* ctx, uint64_t target_entity,
                                            const char* target_name, uint32_t count) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->self || !c->self->bp_hooks_.on_particle_burst) {
            return false;
        }
        return c->self->bp_hooks_.on_particle_burst(
            unpack_entity(target_entity), target_name ? std::string_view(target_name) : std::string_view{}, count);
    };

    vm_ext_api_.set_anim_param = [](void* ctx, uint64_t target_entity,
                                    const char* param_name, uint8_t param_type, float value) -> bool {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->self || !c->self->bp_hooks_.on_set_anim_param) {
            return false;
        }
        return c->self->bp_hooks_.on_set_anim_param(
            unpack_entity(target_entity), param_name ? std::string_view(param_name) : std::string_view{},
            param_type, value);
    };

    vm_ext_api_.emit_event = [](void* ctx, uint64_t source_entity,
                                const char* event_name, float value, const char* payload) {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->self || !event_name || event_name[0] == '\0') {
            return;
        }
        c->self->pending_custom_events_.push_back(QueuedCustomEvent{
            source_entity,
            std::string(event_name),
            value,
            payload ? std::string(payload) : std::string{}
        });
        if (c->self->bp_hooks_.on_custom_event) {
            c->self->bp_hooks_.on_custom_event(
                unpack_entity(source_entity), event_name, value,
                payload ? std::string_view(payload) : std::string_view{});
        }
    };

    vm_ext_api_.spawn_prefab = [](void* ctx, const char* prefab_uri, StratumVec3 pos) -> uint64_t {
        auto* c = static_cast<HostContext*>(ctx);
        if (!c || !c->self || !c->self->bp_hooks_.on_spawn_prefab || !prefab_uri || prefab_uri[0] == '\0') {
            return STRATUM_SCRIPT_NULL_ENTITY;
        }
        const ecs::Entity e = c->self->bp_hooks_.on_spawn_prefab(prefab_uri, Float3{pos.x, pos.y, pos.z});
        return e.is_valid() ? e.packed() : STRATUM_SCRIPT_NULL_ENTITY;
    };
}

ScriptSystem::~ScriptSystem() {
    clear();
}

Result<uint64_t> ScriptSystem::load_module(std::string_view name,
                                           const std::filesystem::path& so_path) {
    if (name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Module name cannot be empty"));
    }
    const uint64_t id = compute_script_id(name);
    if (vm_scripts_.contains(id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Script ID collision between VM script and native module: " + std::string(name)));
    }

    auto it = modules_.find(id);
    if (it != modules_.end()) {
        if (auto st = it->second->reload_from(so_path); !st) {
            return std::unexpected(st.error());
        }
        return id;
    }

    auto host = std::make_unique<ScriptModuleHost>();
    if (auto st = host->load(so_path, &host_api_, &host_ctx_); !st) {
        return std::unexpected(st.error());
    }
    modules_.emplace(id, std::move(host));
    script_names_[id] = std::string(name);
    return id;
}

Result<uint64_t> ScriptSystem::load_module(const std::filesystem::path& so_path) {
    return load_module(so_path.filename().string(), so_path);
}

Result<uint64_t> ScriptSystem::register_module(std::string_view name,
                                               const StratumScriptModuleDesc* desc) {
    if (name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Module name cannot be empty"));
    }
    const uint64_t id = compute_script_id(name);
    if (vm_scripts_.contains(id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Script ID collision between VM script and static module: " + std::string(name)));
    }

    auto host = std::make_unique<ScriptModuleHost>();
    if (auto st = host->load_static(desc, &host_api_, &host_ctx_); !st) {
        return std::unexpected(st.error());
    }
    modules_.insert_or_assign(id, std::move(host));
    script_names_[id] = std::string(name);
    return id;
}

Result<uint64_t> ScriptSystem::register_module(std::string_view name,
                                               const std::filesystem::path& so_path) {
    return load_module(name, so_path);
}

Status ScriptSystem::reload_module(uint64_t script_id) {
    auto it = modules_.find(script_id);
    if (it == modules_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Native script module not registered for reload"));
    }
    return it->second->reload();
}

Status ScriptSystem::reload_module(uint64_t script_id,
                                   const std::filesystem::path& new_so_path) {
    auto it = modules_.find(script_id);
    if (it == modules_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Native script module not registered for reload"));
    }
    return it->second->reload_from(new_so_path);
}

void ScriptSystem::unload_module(uint64_t script_id) noexcept {
    auto it = modules_.find(script_id);
    if (it != modules_.end()) {
        it->second->unload();
        modules_.erase(it);
    }
    script_names_.erase(script_id);
}

Result<uint64_t> ScriptSystem::load_script(std::string_view name,
                                           std::string_view source_text) {
    if (name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Script name cannot be empty"));
    }
    const uint64_t id = compute_script_id(name);
    if (modules_.contains(id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Script ID collision with native module: " + std::string(name)));
    }

    auto prog = ScriptVm::compile(source_text);
    if (!prog) {
        return std::unexpected(prog.error());
    }

    auto it = vm_scripts_.find(id);
    if (it != vm_scripts_.end()) {
        const ScriptProgram old_prog = std::move(it->second.program);
        for (VmInstanceSlot& slot : vm_instances_) {
            if (slot.alive && slot.script_id == id) {
                slot.vm_inst.preserve_from(old_prog, *prog);
            }
        }
        it->second.program = std::move(*prog);
        it->second.file_path.clear();
        it->second.last_mtime = {};
        ++it->second.reload_count;
    } else {
        VmScriptEntry entry;
        entry.program = std::move(*prog);
        vm_scripts_.emplace(id, std::move(entry));
    }
    script_names_[id] = std::string(name);
    return id;
}

Result<uint64_t> ScriptSystem::load_script_file(std::string_view name,
                                                const std::filesystem::path& path) {
    if (name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Script name cannot be empty"));
    }
    const uint64_t id = compute_script_id(name);
    if (modules_.contains(id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Script ID collision with native module: " + std::string(name)));
    }

    auto prog = ScriptVm::compile_file(path);
    if (!prog) {
        return std::unexpected(prog.error());
    }
    return register_script(name, std::move(*prog), path);
}

Result<uint64_t> ScriptSystem::register_script(std::string_view name,
                                               ScriptProgram program,
                                               const std::filesystem::path& file_path) {
    if (name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Script name cannot be empty"));
    }
    const uint64_t id = compute_script_id(name);
    if (modules_.contains(id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Script ID collision with native module: " + std::string(name)));
    }

    std::filesystem::file_time_type mtime{};
    if (!file_path.empty()) {
        std::error_code ec;
        mtime = std::filesystem::last_write_time(file_path, ec);
    }

    auto it = vm_scripts_.find(id);
    if (it != vm_scripts_.end()) {
        const ScriptProgram old_prog = std::move(it->second.program);
        for (VmInstanceSlot& slot : vm_instances_) {
            if (slot.alive && slot.script_id == id) {
                slot.vm_inst.preserve_from(old_prog, program);
            }
        }
        it->second.program = std::move(program);
        it->second.file_path = file_path;
        it->second.last_mtime = mtime;
        ++it->second.reload_count;
    } else {
        VmScriptEntry entry;
        entry.program = std::move(program);
        entry.file_path = file_path;
        entry.last_mtime = mtime;
        vm_scripts_.emplace(id, std::move(entry));
    }
    script_names_[id] = std::string(name);
    return id;
}

Status ScriptSystem::reload_script(uint64_t script_id, std::string_view new_source_text) {
    auto it = vm_scripts_.find(script_id);
    if (it == vm_scripts_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "VM script not registered for reload"));
    }
    auto prog = ScriptVm::compile(new_source_text);
    if (!prog) {
        return std::unexpected(prog.error());
    }
    const ScriptProgram old_prog = std::move(it->second.program);
    for (VmInstanceSlot& slot : vm_instances_) {
        if (slot.alive && slot.script_id == script_id) {
            slot.vm_inst.preserve_from(old_prog, *prog);
        }
    }
    it->second.program = std::move(*prog);
    ++it->second.reload_count;
    return {};
}

Status ScriptSystem::reload_script_file(uint64_t script_id, const std::filesystem::path& path) {
    auto it = vm_scripts_.find(script_id);
    if (it == vm_scripts_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "VM script not registered for file reload"));
    }
    auto prog = ScriptVm::compile_file(path);
    if (!prog) {
        return std::unexpected(prog.error());
    }
    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(path, ec);
    const ScriptProgram old_prog = std::move(it->second.program);
    for (VmInstanceSlot& slot : vm_instances_) {
        if (slot.alive && slot.script_id == script_id) {
            slot.vm_inst.preserve_from(old_prog, *prog);
        }
    }
    it->second.program = std::move(*prog);
    it->second.file_path = path;
    it->second.last_mtime = mtime;
    ++it->second.reload_count;
    return {};
}

void ScriptSystem::unload_script(uint64_t script_id) noexcept {
    for (uint32_t i = 0; i < static_cast<uint32_t>(vm_instances_.size()); ++i) {
        if (vm_instances_[i].alive && vm_instances_[i].script_id == script_id) {
            vm_instances_[i].alive = false;
            vm_instances_[i].script_id = 0;
            vm_instances_[i].entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
            ++vm_instances_[i].generation;
            if (vm_instances_[i].generation == 0) {
                vm_instances_[i].generation = 1;
            }
            free_vm_indices_.push_back(i);
        }
    }
    vm_scripts_.erase(script_id);
    script_names_.erase(script_id);
}

int32_t ScriptSystem::resolve_vm_index(uint32_t handle) const noexcept {
    if (handle == UINT32_MAX) {
        return -1;
    }
    const uint32_t idx = handle & kVmIndexMask;
    const uint32_t gen = handle >> kVmIndexBits;
    if (idx >= vm_instances_.size()) {
        return -1;
    }
    const VmInstanceSlot& slot = vm_instances_[idx];
    if (!slot.alive || slot.generation != gen) {
        return -1;
    }
    return static_cast<int32_t>(idx);
}

Result<uint32_t> ScriptSystem::create_vm_instance(uint64_t script_id, uint64_t entity_packed) {
    auto it = vm_scripts_.find(script_id);
    if (it == vm_scripts_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "VM script not found during instance creation"));
    }

    uint32_t idx = 0;
    if (!free_vm_indices_.empty()) {
        idx = free_vm_indices_.back();
        free_vm_indices_.pop_back();
    } else {
        if (vm_instances_.size() >= kVmIndexMask) {
            return std::unexpected(make_error(ErrorCode::OutOfMemory,
                "Exceeded maximum VM script instance capacity"));
        }
        idx = static_cast<uint32_t>(vm_instances_.size());
        vm_instances_.push_back(VmInstanceSlot{});
    }

    VmInstanceSlot& slot = vm_instances_[idx];
    slot.vm_inst.init_from(it->second.program);
    slot.script_id = script_id;
    slot.entity_packed = entity_packed;
    slot.alive = true;
    if (slot.generation == 0) {
        slot.generation = 1;
    }
    return pack_vm_handle(idx, slot.generation);
}

void ScriptSystem::destroy_vm_instance(uint32_t handle) noexcept {
    const int32_t idx = resolve_vm_index(handle);
    if (idx < 0) {
        return;
    }
    VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
    slot.alive = false;
    slot.script_id = 0;
    slot.entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
    ++slot.generation;
    if (slot.generation == 0) {
        slot.generation = 1;
    }
    free_vm_indices_.push_back(static_cast<uint32_t>(idx));
}

Status ScriptSystem::bind_entity(ecs::World& world, ecs::Entity entity, uint64_t script_id) {
    if (!world.is_alive(entity)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Cannot bind script to dead or null entity"));
    }

    const bool is_mod = modules_.contains(script_id);
    const bool is_vm = vm_scripts_.contains(script_id);
    if (!is_mod && !is_vm) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Unknown script_id passed to ScriptSystem::bind_entity"));
    }

    unbind_entity(world, entity);

    uint32_t handle = UINT32_MAX;
    if (is_mod) {
        // Provide world temporarily if on_init queries entities or transforms.
        host_ctx_.world = &world;
        auto h = modules_.at(script_id)->create_instance(entity.packed());
        host_ctx_.world = nullptr;
        if (!h) {
            return std::unexpected(h.error());
        }
        handle = *h;
    } else {
        auto h = create_vm_instance(script_id, entity.packed());
        if (!h) {
            return std::unexpected(h.error());
        }
        handle = *h;
    }

    ecs::ScriptComponent sc;
    sc.script_id = script_id;
    sc.instance_handle = handle;
    sc.enabled = true;
    world.add_component<ecs::ScriptComponent>(entity, sc);
    return {};
}

void ScriptSystem::unbind_entity(ecs::World& world, ecs::Entity entity) noexcept {
    if (!world.is_alive(entity)) {
        return;
    }
    auto* sc = world.get<ecs::ScriptComponent>(entity);
    if (!sc) {
        return;
    }
    if (sc->instance_handle != UINT32_MAX) {
        if (auto it = modules_.find(sc->script_id); it != modules_.end()) {
            it->second->destroy_instance(sc->instance_handle);
        } else if (vm_scripts_.contains(sc->script_id)) {
            destroy_vm_instance(sc->instance_handle);
        }
        sc->instance_handle = UINT32_MAX;
    }
}

void ScriptSystem::cleanup_orphaned_instances(ecs::World& world) noexcept {
    // 1. Reclaim orphaned VM script instances
    for (uint32_t i = 0; i < static_cast<uint32_t>(vm_instances_.size()); ++i) {
        VmInstanceSlot& slot = vm_instances_[i];
        if (!slot.alive) {
            continue;
        }
        const ecs::Entity e = unpack_entity(slot.entity_packed);
        const auto* sc = world.is_alive(e) ? world.get<ecs::ScriptComponent>(e) : nullptr;
        if (!sc || sc->script_id != slot.script_id ||
            sc->instance_handle != pack_vm_handle(i, slot.generation)) {
            slot.alive = false;
            slot.script_id = 0;
            slot.entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
            ++slot.generation;
            if (slot.generation == 0) {
                slot.generation = 1;
            }
            free_vm_indices_.push_back(i);
        }
    }

    // 2. Reclaim orphaned native C++23 module instances
    ecs::World* prev_world = host_ctx_.world;
    host_ctx_.world = &world;
    for (auto& [script_id, host] : modules_) {
        if (!host) {
            continue;
        }
        host->destroy_instances_if_not(
            [&](uint64_t entity_packed, uint32_t handle) noexcept -> bool {
                const ecs::Entity e = unpack_entity(entity_packed);
                if (!world.is_alive(e)) {
                    return false;
                }
                const auto* sc = world.get<ecs::ScriptComponent>(e);
                return sc != nullptr &&
                       sc->script_id == script_id &&
                       sc->instance_handle == handle;
            });
    }
    host_ctx_.world = prev_world;
}

void ScriptSystem::destroy_all_instances() noexcept {
    for (uint32_t i = 0; i < static_cast<uint32_t>(vm_instances_.size()); ++i) {
        VmInstanceSlot& slot = vm_instances_[i];
        if (!slot.alive) {
            continue;
        }
        slot.alive = false;
        slot.script_id = 0;
        slot.entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
        ++slot.generation;
        if (slot.generation == 0) {
            slot.generation = 1;
        }
        free_vm_indices_.push_back(i);
    }

    ecs::World* prev_world = host_ctx_.world;
    host_ctx_.world = nullptr;
    for (auto& [script_id, host] : modules_) {
        (void)script_id;
        if (!host) {
            continue;
        }
        host->destroy_instances_if_not([](uint64_t, uint32_t) noexcept -> bool {
            return false;
        });
    }
    host_ctx_.world = prev_world;
    pending_custom_events_.clear();
}

void ScriptSystem::prune_unused_scripts(std::span<const uint64_t> keep_ids) noexcept {
    auto is_kept = [&](uint64_t id) noexcept {
        for (uint64_t kid : keep_ids) {
            if (kid == id) {
                return true;
            }
        }
        return false;
    };

    for (auto it = modules_.begin(); it != modules_.end();) {
        if (!is_kept(it->first) && (!it->second || it->second->live_instance_count() == 0)) {
            if (it->second) {
                it->second->unload();
            }
            it = modules_.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = vm_scripts_.begin(); it != vm_scripts_.end();) {
        if (is_kept(it->first)) {
            ++it;
            continue;
        }
        bool has_live = false;
        for (const VmInstanceSlot& slot : vm_instances_) {
            if (slot.alive && slot.script_id == it->first) {
                has_live = true;
                break;
            }
        }
        if (!has_live) {
            it = vm_scripts_.erase(it);
        } else {
            ++it;
        }
    }
}

void ScriptSystem::update(ecs::World& world,
                          physics::PhysicsWorld& physics,
                          const platform::InputSystem& input,
                          audio::AudioSystem* audio,
                          float dt) {
    host_ctx_.self = this;
    host_ctx_.world = &world;
    host_ctx_.physics = &physics;
    host_ctx_.input = &input;
    host_ctx_.audio = audio;

    if (debugger_) {
        debugger_->begin_frame();
    }

    cleanup_orphaned_instances(world);

    update_scratch_.clear();

    // 1. Lazily instantiate unbound ScriptComponents and snapshot active update list
    //    so script callbacks creating/destroying entities cannot invalidate ECS iteration.
    world.each<ecs::ScriptComponent>([&](ecs::Entity e, ecs::ScriptComponent& sc) {
        if (!sc.enabled || sc.script_id == 0) {
            return;
        }
        if (sc.instance_handle == UINT32_MAX) {
            if (auto it = modules_.find(sc.script_id); it != modules_.end()) {
                if (auto h = it->second->create_instance(e.packed())) {
                    sc.instance_handle = *h;
                }
            } else if (vm_scripts_.contains(sc.script_id)) {
                if (auto h = create_vm_instance(sc.script_id, e.packed())) {
                    sc.instance_handle = *h;
                }
            }
        }
        if (sc.instance_handle != UINT32_MAX) {
            update_scratch_.push_back(PendingUpdateItem{e, sc.script_id, sc.instance_handle});
        }
    });

    // Sort active scripts canonically by persistent identity (PersistentId -> Name -> Entity)
    // so execution and custom-event delivery are invariant to ECS archetype chunk swap-back.
    std::sort(update_scratch_.begin(), update_scratch_.end(),
              [&](const PendingUpdateItem& a, const PendingUpdateItem& b) noexcept {
                  const auto* pa = world.get<ecs::PersistentIdComponent>(a.entity);
                  const auto* pb = world.get<ecs::PersistentIdComponent>(b.entity);
                  const bool a_pid = (pa != nullptr && pa->is_valid());
                  const bool b_pid = (pb != nullptr && pb->is_valid());
                  if (a_pid != b_pid) return a_pid;
                  if (a_pid) {
                      if (pa->hi != pb->hi) return pa->hi < pb->hi;
                      if (pa->lo != pb->lo) return pa->lo < pb->lo;
                  }
                  const auto* na = world.get<ecs::NameComponent>(a.entity);
                  const auto* nb = world.get<ecs::NameComponent>(b.entity);
                  const bool a_nm = (na != nullptr && !na->view().empty());
                  const bool b_nm = (nb != nullptr && !nb->view().empty());
                  if (a_nm != b_nm) return a_nm;
                  if (a_nm && na->view() != nb->view()) return na->view() < nb->view();
                  if (a.entity.index != b.entity.index) return a.entity.index < b.entity.index;
                  if (a.entity.generation != b.entity.generation) return a.entity.generation < b.entity.generation;
                  return a.script_id < b.script_id;
              });

    // 2. Execute each active script instance
    for (const PendingUpdateItem& item : update_scratch_) {
        if (!world.is_alive(item.entity)) {
            continue;
        }
        if (auto mod_it = modules_.find(item.script_id); mod_it != modules_.end()) {
            mod_it->second->update_instance(item.instance_handle, dt);
        } else if (auto vm_it = vm_scripts_.find(item.script_id); vm_it != vm_scripts_.end()) {
            const int32_t idx = resolve_vm_index(item.instance_handle);
            if (idx >= 0) {
                VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
                ScriptVmExtApi ext = vm_ext_api_;
                ext.debugger = debugger_;
                ext.active_script_id = item.script_id;
                ScriptVm::execute_frame(
                    vm_it->second.program,
                    slot.vm_inst,
                    host_api_,
                    &host_ctx_,
                    item.entity.packed(),
                    dt,
                    &ext);
            }
        }
    }

    // 3. Deliver any queued custom events emitted during this tick (bounded depth)
    for (int round = 0; round < 4 && !pending_custom_events_.empty(); ++round) {
        auto batch = std::move(pending_custom_events_);
        pending_custom_events_.clear();
        for (const QueuedCustomEvent& ev : batch) {
            for (const PendingUpdateItem& item : update_scratch_) {
                if (!world.is_alive(item.entity)) continue;
                auto vm_it = vm_scripts_.find(item.script_id);
                if (vm_it == vm_scripts_.end()) continue;
                const ScriptProgram& prog = vm_it->second.program;
                const int32_t idx = resolve_vm_index(item.instance_handle);
                if (idx < 0) continue;
                VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
                for (const VmCustomEventHook& hook : prog.custom_event_hooks) {
                    if (std::string_view(prog.get_string(hook.event_str_idx)) == ev.event_name) {
                        slot.vm_inst.last_event_entity = ev.source_entity;
                        slot.vm_inst.last_event_float = ev.value;
                        slot.vm_inst.set_event_payload(ev.payload);
                        ScriptVmExtApi ext = vm_ext_api_;
                        ext.debugger = debugger_;
                        ext.active_script_id = item.script_id;
                        ScriptVm::execute_entry(prog, slot.vm_inst, host_api_, &host_ctx_,
                                                item.entity.packed(), dt, hook.entry_pc, &ext);
                    }
                }
            }
        }
    }

    host_ctx_.world = nullptr;
    host_ctx_.physics = nullptr;
    host_ctx_.input = nullptr;
    host_ctx_.audio = nullptr;
}

void ScriptSystem::update(ecs::World& world,
                          physics::PhysicsWorld& physics,
                          const platform::InputSystem& input,
                          float dt) {
    update(world, physics, input, nullptr, dt);
}

Result<uint32_t> ScriptSystem::poll_hot_reload() {
    uint32_t reloaded = 0;

    for (auto& [id, host] : modules_) {
        (void)id;
        auto res = host->poll_reload();
        if (!res) {
            return std::unexpected(res.error());
        }
        if (*res) {
            ++reloaded;
        }
    }

    for (auto& [id, entry] : vm_scripts_) {
        if (entry.file_path.empty()) {
            continue;
        }
        std::error_code ec;
        if (!std::filesystem::exists(entry.file_path, ec)) {
            continue;
        }
        const auto mtime = std::filesystem::last_write_time(entry.file_path, ec);
        if (ec) {
            continue;
        }

        // Read file to verify content hash even if filesystem timestamp granularity didn't advance
        std::ifstream ifs(entry.file_path, std::ios::binary);
        if (!ifs.is_open()) {
            continue;
        }
        const uint64_t fsize = std::filesystem::file_size(entry.file_path, ec);
        if (ec || fsize == 0 || fsize > ScriptVm::kMaxSourceBytes) {
            continue;
        }
        std::string text;
        text.resize(static_cast<size_t>(fsize));
        ifs.read(text.data(), static_cast<std::streamsize>(fsize));
        if (!ifs) {
            continue;
        }
        const uint64_t h = fnv1a_64(text);
        if (h == entry.program.source_hash) {
            entry.last_mtime = mtime;
            continue;
        }

        if (auto st = reload_script(id, text); !st) {
            return std::unexpected(st.error());
        }
        entry.last_mtime = mtime;
        ++reloaded;
    }

    return reloaded;
}

void ScriptSystem::clear() noexcept {
    for (auto& [id, host] : modules_) {
        (void)id;
        if (host) {
            host->unload();
        }
    }
    modules_.clear();
    vm_scripts_.clear();
    script_names_.clear();
    vm_instances_.clear();
    free_vm_indices_.clear();
    update_scratch_.clear();
    pending_custom_events_.clear();
    host_ctx_ = HostContext{};
    host_ctx_.self = this;
}

size_t ScriptSystem::active_instance_count() const noexcept {
    size_t count = 0;
    for (const auto& [id, host] : modules_) {
        (void)id;
        if (host) {
            count += host->live_instance_count();
        }
    }
    for (const VmInstanceSlot& slot : vm_instances_) {
        if (slot.alive) {
            ++count;
        }
    }
    return count;
}

uint32_t ScriptSystem::module_reload_count(uint64_t script_id) const noexcept {
    if (auto it = modules_.find(script_id); it != modules_.end() && it->second) {
        return it->second->reload_count();
    }
    return 0;
}

uint32_t ScriptSystem::script_reload_count(uint64_t script_id) const noexcept {
    if (auto it = vm_scripts_.find(script_id); it != vm_scripts_.end()) {
        return it->second.reload_count;
    }
    return 0;
}

const ScriptModuleHost* ScriptSystem::get_module_host(uint64_t script_id) const noexcept {
    if (auto it = modules_.find(script_id); it != modules_.end()) {
        return it->second.get();
    }
    return nullptr;
}

const ScriptProgram* ScriptSystem::get_vm_program(uint64_t script_id) const noexcept {
    if (auto it = vm_scripts_.find(script_id); it != vm_scripts_.end()) {
        return &it->second.program;
    }
    return nullptr;
}

const ScriptVmInstance* ScriptSystem::get_entity_vm_instance(const ecs::World& world,
                                                             ecs::Entity entity) const noexcept {
    if (!world.is_alive(entity)) {
        return nullptr;
    }
    const auto* sc = world.get<ecs::ScriptComponent>(entity);
    if (!sc || sc->instance_handle == UINT32_MAX) {
        return nullptr;
    }
    const int32_t idx = resolve_vm_index(sc->instance_handle);
    if (idx < 0) {
        return nullptr;
    }
    return &vm_instances_[static_cast<uint32_t>(idx)].vm_inst;
}

void ScriptSystem::dispatch_trigger_enter(ecs::World& world,
                                          physics::PhysicsWorld& physics,
                                          const platform::InputSystem& input,
                                          audio::AudioSystem* audio,
                                          ecs::Entity self,
                                          ecs::Entity other,
                                          float dt) {
    if (!world.is_alive(self)) return;
    auto* sc = world.get<ecs::ScriptComponent>(self);
    if (!sc || !sc->enabled || sc->script_id == 0u) return;
    auto vm_it = vm_scripts_.find(sc->script_id);
    if (vm_it == vm_scripts_.end() || vm_it->second.program.on_trigger_enter_pc == UINT32_MAX) return;

    const ScriptProgram& prog = vm_it->second.program;
    if (prog.on_trigger_filter_str_idx != UINT32_MAX) {
        const std::string_view filter = prog.get_string(prog.on_trigger_filter_str_idx);
        if (!filter.empty() && world.is_alive(other)) {
            const auto* nc = world.get<ecs::NameComponent>(other);
            if (!nc || nc->view() != filter) {
                return;
            }
        }
    }

    if (sc->instance_handle == UINT32_MAX) {
        if (auto h = create_vm_instance(sc->script_id, self.packed())) {
            sc->instance_handle = *h;
        }
    }
    const int32_t idx = resolve_vm_index(sc->instance_handle);
    if (idx < 0) return;

    host_ctx_.self = this;
    host_ctx_.world = &world;
    host_ctx_.physics = &physics;
    host_ctx_.input = &input;
    host_ctx_.audio = audio;

    VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
    slot.vm_inst.last_event_entity = other.is_valid() ? other.packed() : STRATUM_SCRIPT_NULL_ENTITY;
    ScriptVmExtApi ext = vm_ext_api_;
    ext.debugger = debugger_;
    ext.active_script_id = sc->script_id;
    ScriptVm::execute_entry(prog, slot.vm_inst, host_api_, &host_ctx_,
                            self.packed(), dt, prog.on_trigger_enter_pc, &ext);

    host_ctx_.world = nullptr;
    host_ctx_.physics = nullptr;
    host_ctx_.input = nullptr;
    host_ctx_.audio = nullptr;
}

void ScriptSystem::dispatch_collision(ecs::World& world,
                                      physics::PhysicsWorld& physics,
                                      const platform::InputSystem& input,
                                      audio::AudioSystem* audio,
                                      ecs::Entity self,
                                      ecs::Entity other,
                                      float impulse,
                                      float dt) {
    if (!world.is_alive(self)) return;
    auto* sc = world.get<ecs::ScriptComponent>(self);
    if (!sc || !sc->enabled || sc->script_id == 0u) return;
    auto vm_it = vm_scripts_.find(sc->script_id);
    if (vm_it == vm_scripts_.end() || vm_it->second.program.on_collision_pc == UINT32_MAX) return;

    const ScriptProgram& prog = vm_it->second.program;
    if (prog.on_collision_filter_str_idx != UINT32_MAX) {
        const std::string_view filter = prog.get_string(prog.on_collision_filter_str_idx);
        if (!filter.empty() && world.is_alive(other)) {
            const auto* nc = world.get<ecs::NameComponent>(other);
            if (!nc || nc->view() != filter) {
                return;
            }
        }
    }

    if (sc->instance_handle == UINT32_MAX) {
        if (auto h = create_vm_instance(sc->script_id, self.packed())) {
            sc->instance_handle = *h;
        }
    }
    const int32_t idx = resolve_vm_index(sc->instance_handle);
    if (idx < 0) return;

    host_ctx_.self = this;
    host_ctx_.world = &world;
    host_ctx_.physics = &physics;
    host_ctx_.input = &input;
    host_ctx_.audio = audio;

    VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
    slot.vm_inst.last_event_entity = other.is_valid() ? other.packed() : STRATUM_SCRIPT_NULL_ENTITY;
    slot.vm_inst.last_event_float = impulse;
    ScriptVmExtApi ext = vm_ext_api_;
    ext.debugger = debugger_;
    ext.active_script_id = sc->script_id;
    ScriptVm::execute_entry(prog, slot.vm_inst, host_api_, &host_ctx_,
                            self.packed(), dt, prog.on_collision_pc, &ext);

    host_ctx_.world = nullptr;
    host_ctx_.physics = nullptr;
    host_ctx_.input = nullptr;
    host_ctx_.audio = nullptr;
}

void ScriptSystem::dispatch_custom_event(ecs::World& world,
                                         physics::PhysicsWorld& physics,
                                         const platform::InputSystem& input,
                                         audio::AudioSystem* audio,
                                         std::string_view event_name,
                                         float value,
                                         std::string_view payload,
                                         float dt) {
    if (event_name.empty()) return;
    host_ctx_.self = this;
    host_ctx_.world = &world;
    host_ctx_.physics = &physics;
    host_ctx_.input = &input;
    host_ctx_.audio = audio;

    update_scratch_.clear();
    world.each<ecs::ScriptComponent>([&](ecs::Entity e, ecs::ScriptComponent& sc) {
        if (!sc.enabled || sc.script_id == 0u) return;
        if (!vm_scripts_.contains(sc.script_id)) return;
        if (sc.instance_handle == UINT32_MAX) {
            if (auto h = create_vm_instance(sc.script_id, e.packed())) {
                sc.instance_handle = *h;
            }
        }
        if (sc.instance_handle != UINT32_MAX) {
            update_scratch_.push_back(PendingUpdateItem{e, sc.script_id, sc.instance_handle});
        }
    });

    for (const PendingUpdateItem& item : update_scratch_) {
        if (!world.is_alive(item.entity)) continue;
        auto vm_it = vm_scripts_.find(item.script_id);
        if (vm_it == vm_scripts_.end()) continue;
        const ScriptProgram& prog = vm_it->second.program;
        const int32_t idx = resolve_vm_index(item.instance_handle);
        if (idx < 0) continue;
        VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
        for (const VmCustomEventHook& hook : prog.custom_event_hooks) {
            if (std::string_view(prog.get_string(hook.event_str_idx)) == event_name) {
                slot.vm_inst.last_event_float = value;
                slot.vm_inst.set_event_payload(payload);
                ScriptVmExtApi ext = vm_ext_api_;
                ext.debugger = debugger_;
                ext.active_script_id = item.script_id;
                ScriptVm::execute_entry(prog, slot.vm_inst, host_api_, &host_ctx_,
                                        item.entity.packed(), dt, hook.entry_pc, &ext);
            }
        }
    }

    host_ctx_.world = nullptr;
    host_ctx_.physics = nullptr;
    host_ctx_.input = nullptr;
    host_ctx_.audio = nullptr;
}

void ScriptSystem::continue_paused_instances(ecs::World& world,
                                             physics::PhysicsWorld& physics,
                                             const platform::InputSystem& input,
                                             audio::AudioSystem* audio,
                                             float dt) {
    host_ctx_.self = this;
    host_ctx_.world = &world;
    host_ctx_.physics = &physics;
    host_ctx_.input = &input;
    host_ctx_.audio = audio;

    for (VmInstanceSlot& slot : vm_instances_) {
        if (!slot.alive || !slot.vm_inst.is_paused) continue;
        auto vm_it = vm_scripts_.find(slot.script_id);
        if (vm_it == vm_scripts_.end()) continue;
        ScriptVmExtApi ext = vm_ext_api_;
        ext.debugger = debugger_;
        ext.active_script_id = slot.script_id;
        ScriptVm::resume_paused(vm_it->second.program, slot.vm_inst, host_api_, &host_ctx_,
                                slot.entity_packed, dt, &ext);
    }

    host_ctx_.world = nullptr;
    host_ctx_.physics = nullptr;
    host_ctx_.input = nullptr;
    host_ctx_.audio = nullptr;
}

std::vector<BlueprintWatchEntry> ScriptSystem::inspect_entity_variables(
    const ecs::World& world,
    ecs::Entity entity) const {
    if (!world.is_alive(entity)) {
        return {};
    }
    const auto* sc = world.get<ecs::ScriptComponent>(entity);
    if (!sc || sc->script_id == 0u || sc->instance_handle == UINT32_MAX) {
        return {};
    }
    auto vm_it = vm_scripts_.find(sc->script_id);
    if (vm_it == vm_scripts_.end()) {
        return {};
    }
    const int32_t idx = resolve_vm_index(sc->instance_handle);
    if (idx < 0) {
        return {};
    }
    return BlueprintDebugger::inspect_variables(
        vm_it->second.program, vm_instances_[static_cast<uint32_t>(idx)].vm_inst);
}

Result<bool> ScriptSystem::capture_entity_script_state(const ecs::World& world,
                                                       ecs::Entity entity,
                                                       ScriptInstanceSnapshot& out) const {
    out = ScriptInstanceSnapshot{};
    if (!world.is_alive(entity)) {
        return false;
    }
    const auto* sc = world.get<ecs::ScriptComponent>(entity);
    if (!sc || sc->script_id == 0) {
        return false;
    }

    out.script_id = sc->script_id;
    out.enabled = sc->enabled;
    if (auto nit = script_names_.find(sc->script_id); nit != script_names_.end()) {
        out.script_uri = nit->second;
    }

    if (auto mit = modules_.find(sc->script_id); mit != modules_.end() && mit->second) {
        out.is_native_module = true;
        if (sc->instance_handle != UINT32_MAX && mit->second->is_valid_instance(sc->instance_handle)) {
            auto bytes_res = mit->second->serialize_instance_state(sc->instance_handle);
            if (!bytes_res) {
                return std::unexpected(bytes_res.error());
            }
            out.native_state = std::move(*bytes_res);
        }
        return true;
    }

    if (auto vit = vm_scripts_.find(sc->script_id); vit != vm_scripts_.end()) {
        out.is_native_module = false;
        const int32_t idx = resolve_vm_index(sc->instance_handle);
        if (idx >= 0) {
            const VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
            const ScriptProgram& prog = vit->second.program;
            out.vm_initialized = slot.vm_inst.initialized;
            out.vm_vars.reserve(prog.var_inits.size());
            for (const VmVarInit& v : prog.var_inits) {
                if (v.reg_idx < ScriptVmInstance::kMaxRegisters) {
                    out.vm_vars.push_back(VmVarSnapshot{
                        v.name_hash,
                        v.reg_idx,
                        slot.vm_inst.regs[v.reg_idx]
                    });
                }
            }
            const uint32_t reg_count = std::min<uint32_t>(
                prog.register_count, ScriptVmInstance::kMaxRegisters);
            out.vm_registers.resize(reg_count);
            for (uint32_t r = 0; r < reg_count; ++r) {
                out.vm_registers[r] = slot.vm_inst.regs[r];
            }
            out.has_extended_vm_state = true;
            out.entity_regs = slot.vm_inst.entity_regs;
            out.string_regs = slot.vm_inst.string_regs;
            out.dynamic_strings.clear();
            out.dynamic_strings.reserve(ScriptVmInstance::kDynamicStringSlots);
            for (const auto& ds : slot.vm_inst.dynamic_strings) {
                out.dynamic_strings.emplace_back(ds.data());
            }
            out.last_event_entity = slot.vm_inst.last_event_entity;
            out.last_event_float = slot.vm_inst.last_event_float;
            out.last_event_str_idx = slot.vm_inst.last_event_str_idx;
            out.paused_pc = slot.vm_inst.paused_pc;
            out.paused_node_id = slot.vm_inst.paused_node_id;
            out.is_paused = slot.vm_inst.is_paused;
        }
        return true;
    }

    return true;
}

std::vector<ScriptSystem::PendingCustomEventSnapshot>
ScriptSystem::capture_pending_custom_events() const {
    std::vector<PendingCustomEventSnapshot> out;
    out.reserve(pending_custom_events_.size());
    for (const QueuedCustomEvent& qe : pending_custom_events_) {
        out.push_back(PendingCustomEventSnapshot{
            qe.source_entity, qe.event_name, qe.value, qe.payload
        });
    }
    return out;
}

void ScriptSystem::restore_pending_custom_events(std::span<const PendingCustomEventSnapshot> events) {
    pending_custom_events_.clear();
    pending_custom_events_.reserve(events.size());
    for (const PendingCustomEventSnapshot& ev : events) {
        pending_custom_events_.push_back(QueuedCustomEvent{
            ev.source_entity, ev.event_name, ev.value, ev.payload
        });
    }
}

Status ScriptSystem::restore_entity_script_state(ecs::World& world,
                                                 ecs::Entity entity,
                                                 const ScriptInstanceSnapshot& snap) {
    if (!world.is_alive(entity)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Cannot restore script state onto dead entity"));
    }

    uint64_t sid = snap.script_id;
    if (sid == 0 && !snap.script_uri.empty()) {
        sid = compute_script_id(snap.script_uri);
    }
    if (sid == 0) {
        return {};
    }

    const bool has_mod = modules_.contains(sid);
    const bool has_vm = vm_scripts_.contains(sid);
    if (has_mod && !snap.is_native_module) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Script kind mismatch during restore: registered native module but save contains VM state"));
    }
    if (has_vm && snap.is_native_module) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Script kind mismatch during restore: registered VM script but save contains native module state"));
    }
    if (has_vm) {
        if (snap.vm_registers.size() > ScriptVmInstance::kMaxRegisters) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved VM register array exceeds ScriptVmInstance::kMaxRegisters"));
        }
        for (float rv : snap.vm_registers) {
            if (!std::isfinite(rv)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Saved VM register contains non-finite value"));
            }
        }
        for (const VmVarSnapshot& sv : snap.vm_vars) {
            if (sv.reg_idx >= ScriptVmInstance::kMaxRegisters || !std::isfinite(sv.value)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Saved VM variable has invalid register index or non-finite value"));
            }
        }
    }
    if (!has_mod && !has_vm) {
        ecs::ScriptComponent sc{};
        sc.script_id = sid;
        sc.instance_handle = UINT32_MAX;
        sc.enabled = snap.enabled;
        world.add_component<ecs::ScriptComponent>(entity, sc);
        return {};
    }

    auto* existing = world.get<ecs::ScriptComponent>(entity);
    bool valid_existing = false;
    if (existing && existing->script_id == sid && existing->instance_handle != UINT32_MAX) {
        if (has_mod) {
            valid_existing = modules_.at(sid)->is_valid_instance(existing->instance_handle);
        } else {
            valid_existing = (resolve_vm_index(existing->instance_handle) >= 0);
        }
    }

    if (!valid_existing) {
        if (auto st = bind_entity(world, entity, sid); !st) {
            return st;
        }
    }

    auto* sc = world.get<ecs::ScriptComponent>(entity);
    if (!sc) {
        return std::unexpected(make_error(ErrorCode::Internal,
            "Missing ScriptComponent immediately after bind_entity"));
    }
    sc->enabled = snap.enabled;

    if (has_mod) {
        if (!snap.native_state.empty()) {
            host_ctx_.world = &world;
            const Status st = modules_.at(sid)->deserialize_instance_state(
                sc->instance_handle, snap.native_state);
            host_ctx_.world = nullptr;
            if (!st) {
                return st;
            }
        }
        return {};
    }

    const int32_t idx = resolve_vm_index(sc->instance_handle);
    if (idx < 0) {
        return std::unexpected(make_error(ErrorCode::Internal,
            "Invalid VM instance handle during restore_entity_script_state"));
    }
    VmInstanceSlot& slot = vm_instances_[static_cast<uint32_t>(idx)];
    const ScriptProgram& prog = vm_scripts_.at(sid).program;
    slot.vm_inst.init_from(prog);

    const size_t reg_n = std::min<size_t>(snap.vm_registers.size(), ScriptVmInstance::kMaxRegisters);
    for (size_t r = 0; r < reg_n; ++r) {
        slot.vm_inst.regs[r] = snap.vm_registers[r];
    }

    for (const VmVarSnapshot& sv : snap.vm_vars) {
        bool matched = false;
        for (const VmVarInit& vi : prog.var_inits) {
            if (vi.name_hash == sv.name_hash && vi.reg_idx < ScriptVmInstance::kMaxRegisters) {
                slot.vm_inst.regs[vi.reg_idx] = sv.value;
                matched = true;
                break;
            }
        }
        if (!matched && sv.reg_idx < ScriptVmInstance::kMaxRegisters) {
            slot.vm_inst.regs[sv.reg_idx] = sv.value;
        }
    }
    slot.vm_inst.initialized = snap.vm_initialized;
    if (snap.has_extended_vm_state) {
        slot.vm_inst.entity_regs = snap.entity_regs;
        slot.vm_inst.string_regs = snap.string_regs;
        for (size_t di = 0u; di < ScriptVmInstance::kDynamicStringSlots; ++di) {
            if (di < snap.dynamic_strings.size()) {
                ScriptVmInstance::copy_into_slot(slot.vm_inst.dynamic_strings[di], snap.dynamic_strings[di]);
            } else {
                slot.vm_inst.dynamic_strings[di][0] = '\0';
            }
        }
        slot.vm_inst.last_event_entity = snap.last_event_entity;
        slot.vm_inst.last_event_float = std::isfinite(snap.last_event_float) ? snap.last_event_float : 0.0f;
        slot.vm_inst.last_event_str_idx = snap.last_event_str_idx;
        slot.vm_inst.paused_pc = snap.paused_pc;
        slot.vm_inst.paused_node_id = snap.paused_node_id;
        slot.vm_inst.is_paused = snap.is_paused;
    }
    return {};
}

uint64_t ScriptSystem::compute_state_hash(const ecs::World* world) const noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    auto mix_u8 = [](uint64_t& h, uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u32 = [&](uint64_t& h, uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_u64 = [&](uint64_t& h, uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](uint64_t& h, float v) noexcept {
        if (v == 0.0f) {
            v = 0.0f;
        }
        mix_u32(h, std::bit_cast<uint32_t>(v));
    };
    auto mix_bytes = [&](uint64_t& h, const void* ptr, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0u; i < len; ++i) {
            mix_u8(h, p[i]);
        }
    };
    auto mix_str = [&](uint64_t& h, std::string_view sv) noexcept {
        mix_u64(h, static_cast<uint64_t>(sv.size()));
        if (!sv.empty()) {
            mix_bytes(h, sv.data(), sv.size());
        }
    };
    auto mix_entity_ref = [&](uint64_t& h, uint64_t packed) noexcept {
        if (packed == STRATUM_SCRIPT_NULL_ENTITY) {
            mix_u8(h, 0u);
            return;
        }
        if (world != nullptr) {
            const ecs::Entity ent = unpack_entity(packed);
            if (world->is_alive(ent)) {
                if (const auto* pid = world->get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                    mix_u8(h, 1u);
                    mix_u64(h, pid->hi);
                    mix_u64(h, pid->lo);
                    return;
                }
                if (const auto* nc = world->get<ecs::NameComponent>(ent); nc && !nc->view().empty()) {
                    uint64_t dhi = 0ULL;
                    uint64_t dlo = 0ULL;
                    derive_dynamic_persistent_id(nc->view(), dhi, dlo);
                    mix_u8(h, 1u);
                    mix_u64(h, dhi);
                    mix_u64(h, dlo);
                    return;
                }
            }
        }
        mix_u8(h, 3u);
        mix_u64(h, packed);
    };

    uint64_t h = kFnv1a64OffsetBasis;

    try {
        // 1. Canonical sorted hash over all live VM / Blueprint instances
        struct VmHashEntry {
            uint32_t slot_index = 0u;
            uint64_t script_id = 0u;
            uint64_t entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
            bool has_name = false;
            std::string_view name;
            bool enabled = true;
        };

        std::vector<VmHashEntry> vm_entries;
        vm_entries.reserve(vm_instances_.size());
        for (uint32_t i = 0u; i < static_cast<uint32_t>(vm_instances_.size()); ++i) {
            const VmInstanceSlot& slot = vm_instances_[i];
            if (!slot.alive) {
                continue;
            }
            VmHashEntry entry{};
            entry.slot_index = i;
            entry.script_id = slot.script_id;
            entry.entity_packed = slot.entity_packed;
            if (world != nullptr && slot.entity_packed != STRATUM_SCRIPT_NULL_ENTITY) {
                const ecs::Entity ent = unpack_entity(slot.entity_packed);
                if (world->is_alive(ent)) {
                    if (const auto* nc = world->get<ecs::NameComponent>(ent)) {
                        entry.has_name = true;
                        entry.name = nc->view();
                    }
                    if (const auto* sc = world->get<ecs::ScriptComponent>(ent)) {
                        entry.enabled = sc->enabled;
                    }
                }
            }
            vm_entries.push_back(entry);
        }

        std::sort(vm_entries.begin(), vm_entries.end(),
                  [](const VmHashEntry& a, const VmHashEntry& b) noexcept {
                      if (a.has_name != b.has_name) {
                          return a.has_name;
                      }
                      if (a.has_name && a.name != b.name) {
                          return a.name < b.name;
                      }
                      if (a.entity_packed != b.entity_packed) {
                          return a.entity_packed < b.entity_packed;
                      }
                      if (a.script_id != b.script_id) {
                          return a.script_id < b.script_id;
                      }
                      return a.slot_index < b.slot_index;
                  });

        mix_u64(h, static_cast<uint64_t>(vm_entries.size()));
        for (const VmHashEntry& entry : vm_entries) {
            const VmInstanceSlot& slot = vm_instances_[entry.slot_index];
            const ScriptVmInstance& inst = slot.vm_inst;
            const auto vit = vm_scripts_.find(slot.script_id);
            const ScriptProgram* prog = (vit != vm_scripts_.end()) ? &vit->second.program : nullptr;

            mix_u8(h, entry.has_name ? 1u : 0u);
            if (entry.has_name) {
                mix_str(h, entry.name);
            } else {
                mix_u64(h, entry.entity_packed);
            }
            mix_u64(h, entry.script_id);
            mix_u8(h, entry.enabled ? 1u : 0u);
            mix_u8(h, inst.initialized ? 1u : 0u);
            mix_u8(h, inst.is_paused ? 1u : 0u);
            mix_u32(h, inst.paused_pc);
            mix_u32(h, inst.paused_node_id);
            mix_entity_ref(h, inst.last_event_entity);
            mix_f32(h, inst.last_event_float);
            mix_u32(h, inst.last_event_str_idx);
            if (prog != nullptr && inst.last_event_str_idx != UINT32_MAX) {
                const char* ev_s = inst.resolve_string(*prog, inst.last_event_str_idx);
                mix_str(h, ev_s ? std::string_view(ev_s) : std::string_view{});
            }

            // Hash ALL live registers (covers .stscript vars, Blueprint vars, Delay timers, DoOnce, Gate)
            const uint32_t reg_count = (prog != nullptr)
                ? std::min<uint32_t>(prog->register_count, ScriptVmInstance::kMaxRegisters)
                : ScriptVmInstance::kMaxRegisters;
            mix_u32(h, reg_count);
            for (uint32_t r = 0u; r < reg_count; ++r) {
                mix_f32(h, inst.regs[r]);
            }
            if (prog != nullptr) {
                mix_u64(h, static_cast<uint64_t>(prog->var_inits.size()));
                for (const VmVarInit& vi : prog->var_inits) {
                    mix_u64(h, vi.name_hash);
                    if (vi.reg_idx < ScriptVmInstance::kMaxRegisters) {
                        mix_f32(h, inst.regs[vi.reg_idx]);
                    }
                }
            }

            for (uint32_t er = 0u; er < ScriptVmInstance::kMaxEntityRegs; ++er) {
                mix_entity_ref(h, inst.entity_regs[er]);
            }
            for (uint32_t sr = 0u; sr < ScriptVmInstance::kMaxStringRegs; ++sr) {
                const uint32_t sidx = inst.string_regs[sr];
                mix_u8(h, sidx != UINT32_MAX ? 1u : 0u);
                if (sidx != UINT32_MAX) {
                    if (prog != nullptr) {
                        const char* txt = inst.resolve_string(*prog, sidx);
                        mix_str(h, txt ? std::string_view(txt) : std::string_view{});
                    } else if ((sidx & ScriptVmInstance::kDynamicStringBase) != 0u) {
                        const uint32_t dslot = sidx & ~ScriptVmInstance::kDynamicStringBase;
                        if (dslot < ScriptVmInstance::kDynamicStringSlots) {
                            mix_str(h, std::string_view(inst.dynamic_strings[dslot].data()));
                        }
                    } else {
                        mix_u32(h, sidx);
                    }
                }
            }
        }

        // 2. Canonical sorted hash over native C++23 module instances (when World is provided)
        struct ModHashEntry {
            ecs::Entity entity = ecs::Entity::null();
            uint64_t script_id = 0u;
            uint32_t handle = UINT32_MAX;
            bool has_name = false;
            std::string_view name;
            bool enabled = true;
        };

        std::vector<ModHashEntry> mod_entries;
        if (world != nullptr && !modules_.empty()) {
            world->each<ecs::ScriptComponent>(
                [&](ecs::Entity e, const ecs::ScriptComponent& sc) {
                    if (sc.instance_handle == UINT32_MAX || !modules_.contains(sc.script_id)) {
                        return;
                    }
                    ModHashEntry me{};
                    me.entity = e;
                    me.script_id = sc.script_id;
                    me.handle = sc.instance_handle;
                    me.enabled = sc.enabled;
                    if (const auto* nc = world->get<ecs::NameComponent>(e)) {
                        me.has_name = true;
                        me.name = nc->view();
                    }
                    mod_entries.push_back(me);
                });

            std::sort(mod_entries.begin(), mod_entries.end(),
                      [](const ModHashEntry& a, const ModHashEntry& b) noexcept {
                          if (a.has_name != b.has_name) {
                              return a.has_name;
                          }
                          if (a.has_name && a.name != b.name) {
                              return a.name < b.name;
                          }
                          if (a.entity.index != b.entity.index) {
                              return a.entity.index < b.entity.index;
                          }
                          if (a.entity.generation != b.entity.generation) {
                              return a.entity.generation < b.entity.generation;
                          }
                          return a.script_id < b.script_id;
                      });
        }

        mix_u64(h, static_cast<uint64_t>(mod_entries.size()));
        for (const ModHashEntry& me : mod_entries) {
            mix_u8(h, me.has_name ? 1u : 0u);
            if (me.has_name) {
                mix_str(h, me.name);
            } else {
                mix_u32(h, me.entity.index);
                mix_u32(h, me.entity.generation);
            }
            mix_u64(h, me.script_id);
            mix_u8(h, me.enabled ? 1u : 0u);
            if (const auto mit = modules_.find(me.script_id); mit != modules_.end() && mit->second) {
                if (auto bytes = mit->second->serialize_instance_state(me.handle); bytes) {
                    mix_u64(h, static_cast<uint64_t>(bytes->size()));
                    if (!bytes->empty()) {
                        mix_bytes(h, bytes->data(), bytes->size());
                    }
                }
            }
        }

        // 3. Pending queued custom Blueprint events
        mix_u64(h, static_cast<uint64_t>(pending_custom_events_.size()));
        for (const QueuedCustomEvent& qe : pending_custom_events_) {
            mix_entity_ref(h, qe.source_entity);
            mix_str(h, qe.event_name);
            mix_f32(h, qe.value);
            mix_str(h, qe.payload);
        }
    } catch (...) {
        // noexcept guarantee: return partial deterministic hash on unexpected OOM
    }

    return h;
}

} // namespace stratum::scripting
