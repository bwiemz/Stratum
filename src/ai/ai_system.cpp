#include "stratum/ai/ai_system.hpp"

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <unordered_set>

namespace stratum::ai {

namespace {

uint64_t hash_u64(uint64_t seed, uint64_t v) noexcept {
    return hash_bytes(&v, sizeof(v), seed);
}

uint64_t hash_f32(uint64_t seed, float v) noexcept {
    if (std::isnan(v)) {
        const uint32_t nan_bits = 0x7FC00000u;
        return hash_bytes(&nan_bits, sizeof(nan_bits), seed);
    }
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return hash_bytes(&bits, sizeof(bits), seed);
}

struct CanonicalEntityKey {
    bool has_pid = false;
    uint64_t pid_hi = 0ULL;
    uint64_t pid_lo = 0ULL;
    bool has_name = false;
    std::string_view name{};
    uint64_t packed = 0ULL;
};

CanonicalEntityKey make_canonical_entity_key(const ecs::World* world, ecs::Entity e) noexcept {
    CanonicalEntityKey k{};
    k.packed = e.packed();
    if (world != nullptr && world->is_alive(e)) {
        if (const auto* pid = world->get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
            k.has_pid = true;
            k.pid_hi = pid->hi;
            k.pid_lo = pid->lo;
        }
        if (const auto* nc = world->get<ecs::NameComponent>(e); nc && !nc->view().empty()) {
            k.has_name = true;
            k.name = nc->view();
            if (!k.has_pid) {
                k.has_pid = true;
                derive_dynamic_persistent_id(nc->view(), k.pid_hi, k.pid_lo);
            }
        }
    }
    return k;
}

bool canonical_key_less(const CanonicalEntityKey& a, const CanonicalEntityKey& b) noexcept {
    if (a.has_pid != b.has_pid) return a.has_pid;
    if (a.has_pid) {
        if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
        if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
    }
    if (a.has_name != b.has_name) return a.has_name;
    if (a.has_name && a.name != b.name) return a.name < b.name;
    return a.packed < b.packed;
}

Vec3 derive_entity_forward(const ecs::World& world,
                           ecs::Entity entity,
                           const nav::CrowdManager* crowd,
                           nav::CrowdAgentHandle crowd_handle,
                           Vec3 fallback_facing) noexcept {
    if (crowd && crowd_handle != nav::kInvalidCrowdAgent) {
        if (const nav::CrowdAgent* ca = crowd->get_agent(crowd_handle)) {
            Vec3 v = ca->velocity;
            v.y = 0.0f;
            const float vl = length(v);
            if (vl > 0.08f) {
                return v * (1.0f / vl);
            }
            Vec3 dv = ca->desired_velocity;
            dv.y = 0.0f;
            const float dvl = length(dv);
            if (dvl > 0.08f) {
                return dv * (1.0f / dvl);
            }
        }
    }
    if (const auto* tf = world.get<ecs::TransformComponent>(entity)) {
        const Quat q = tf->rotation;
        const bool is_identity = (std::abs(q.x) < 1e-5f && std::abs(q.y) < 1e-5f &&
                                  std::abs(q.z) < 1e-5f && std::abs(std::abs(q.w) - 1.0f) < 1e-5f);
        if (!is_identity) {
            Vec3 fwd = q.rotate(Vec3(0.0f, 0.0f, 1.0f));
            fwd.y = 0.0f;
            const float fl = length(fwd);
            if (fl > 1e-4f) {
                return fwd * (1.0f / fl);
            }
        }
    }
    Vec3 fb = fallback_facing;
    fb.y = 0.0f;
    const float fbl = length(fb);
    return (fbl > 1e-4f) ? (fb * (1.0f / fbl)) : Vec3(0.0f, 0.0f, 1.0f);
}

} // namespace

AiSystem::~AiSystem() {
    shutdown();
}

void AiSystem::shutdown() noexcept {
    agents_.clear();
    bt_assets_.clear();
    extra_targets_.clear();
    perception_.clear();
    leaf_registry_.clear();
    on_emit_sound_ = nullptr;
    on_set_anim_param_ = nullptr;
    total_ticks_ = 0u;
    rng_seed_ = 0ULL;
    rng_state_ = 0xD1B54A32D192ED03ULL;
    release_tracked_bytes();
}

void AiSystem::sync_tracked_bytes() noexcept {
    size_t total = bt_assets_.size() * sizeof(BehaviorTreeAsset) +
                   extra_targets_.size() * sizeof(RegisteredTarget) +
                   agents_.size() * sizeof(AiAgentRuntime);
    for (const auto& [id, bt] : bt_assets_) {
        (void)id;
        total += bt.nodes.capacity() * sizeof(BtNode);
    }
    if (total > tracked_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::AI, total - tracked_bytes_);
    } else if (tracked_bytes_ > total) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_ - total);
    }
    tracked_bytes_ = total;
}

void AiSystem::release_tracked_bytes() noexcept {
    if (tracked_bytes_ > 0u) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_);
        tracked_bytes_ = 0u;
    }
}

Result<uint64_t> AiSystem::register_behavior_tree(std::string_view uri,
                                                  BehaviorTreeAsset asset) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "BehaviorTree URI must not be empty"));
    }
    if (auto vst = validate_behavior_tree(asset); !vst) {
        return std::unexpected(vst.error());
    }
    const uint64_t id = assets::AssetRegistry::compute_asset_id(uri);
    bt_assets_.insert_or_assign(id, std::move(asset));
    sync_tracked_bytes();
    return id;
}

Result<uint64_t> AiSystem::load_behavior_tree(std::string_view uri,
                                              const std::filesystem::path& resolved_path) {
    auto loaded = load_stbt(resolved_path);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    return register_behavior_tree(uri, std::move(*loaded));
}

const BehaviorTreeAsset* AiSystem::get_behavior_tree(uint64_t asset_id) const noexcept {
    auto it = bt_assets_.find(asset_id);
    return (it != bt_assets_.end()) ? &it->second : nullptr;
}

bool AiSystem::has_behavior_tree(uint64_t asset_id) const noexcept {
    return bt_assets_.contains(asset_id);
}

Status AiSystem::bind_agent(ecs::Entity entity, uint64_t bt_asset_id) {
    if (!entity.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot bind AI agent to null entity"));
    }
    const BehaviorTreeAsset* asset = get_behavior_tree(bt_asset_id);
    if (!asset) {
        return std::unexpected(make_error(ErrorCode::NotFound, "BehaviorTree asset_id not registered in AiSystem"));
    }
    BtInstance next_bt;
    if (auto st = next_bt.init(*asset); !st) {
        return st;
    }

    AiAgentRuntime& rt = agents_[entity.packed()];
    rt.entity = entity;
    rt.bt_asset_id = bt_asset_id;
    rt.bt = std::move(next_bt);
    rt.blackboard.clear();
    rt.patrol_initialized = false;
    perception_.remove_agent(entity);
    sync_tracked_bytes();
    return {};
}

Status AiSystem::bind_agent(ecs::Entity entity, const BehaviorTreeAsset& inline_asset) {
    if (!entity.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot bind AI agent to null entity"));
    }
    BtInstance next_bt;
    if (auto st = next_bt.init(inline_asset); !st) {
        return st;
    }

    AiAgentRuntime& rt = agents_[entity.packed()];
    rt.entity = entity;
    rt.bt_asset_id = next_bt.asset_hash();
    rt.bt = std::move(next_bt);
    rt.blackboard.clear();
    rt.patrol_initialized = false;
    perception_.remove_agent(entity);
    sync_tracked_bytes();
    return {};
}

void AiSystem::unbind_agent(ecs::Entity entity) noexcept {
    if (agents_.erase(entity.packed()) > 0u) {
        perception_.remove_agent(entity);
        sync_tracked_bytes();
    }
}

void AiSystem::reclaim_orphaned_entities(const ecs::World& world) noexcept {
    bool changed = false;
    for (auto it = agents_.begin(); it != agents_.end();) {
        const ecs::Entity e = it->second.entity;
        if (!world.is_alive(e) || !world.has<ecs::AiAgentComponent>(e)) {
            perception_.remove_agent(e);
            it = agents_.erase(it);
            changed = true;
        } else {
            ++it;
        }
    }
    for (auto it = extra_targets_.begin(); it != extra_targets_.end();) {
        if (!world.is_alive(it->second.entity)) {
            it = extra_targets_.erase(it);
            changed = true;
        } else {
            ++it;
        }
    }
    if (changed) {
        sync_tracked_bytes();
    }
}

void AiSystem::set_agent_crowd_handle(ecs::Entity entity, nav::CrowdAgentHandle handle) noexcept {
    auto it = agents_.find(entity.packed());
    if (it != agents_.end()) {
        it->second.crowd_handle = handle;
    }
}

void AiSystem::set_agent_controller(ecs::Entity entity, physics::CharacterController* controller) noexcept {
    auto it = agents_.find(entity.packed());
    if (it != agents_.end()) {
        it->second.controller = controller;
    }
}

void AiSystem::set_agent_facing(ecs::Entity entity, Vec3 forward) noexcept {
    auto it = agents_.find(entity.packed());
    if (it != agents_.end() && std::isfinite(forward.x) && std::isfinite(forward.y) && std::isfinite(forward.z)) {
        forward.y = 0.0f;
        const float fl = length(forward);
        if (fl > 1e-4f) {
            it->second.facing = forward * (1.0f / fl);
        }
    }
}

AiAgentRuntime* AiSystem::get_agent(ecs::Entity entity) noexcept {
    auto it = agents_.find(entity.packed());
    return (it != agents_.end()) ? &it->second : nullptr;
}

const AiAgentRuntime* AiSystem::get_agent(ecs::Entity entity) const noexcept {
    auto it = agents_.find(entity.packed());
    return (it != agents_.end()) ? &it->second : nullptr;
}

Blackboard* AiSystem::get_blackboard(ecs::Entity entity) noexcept {
    auto* a = get_agent(entity);
    return a ? &a->blackboard : nullptr;
}

const Blackboard* AiSystem::get_blackboard(ecs::Entity entity) const noexcept {
    const auto* a = get_agent(entity);
    return a ? &a->blackboard : nullptr;
}

bool AiSystem::has_agent(ecs::Entity entity) const noexcept {
    return agents_.contains(entity.packed());
}

void AiSystem::register_target_entity(ecs::Entity entity, uint32_t team_id, float threat_multiplier) {
    if (!entity.is_valid() || !std::isfinite(threat_multiplier) || threat_multiplier < 0.0f) return;
    extra_targets_.insert_or_assign(entity.packed(), RegisteredTarget{entity, team_id, threat_multiplier});
    sync_tracked_bytes();
}

void AiSystem::unregister_target_entity(ecs::Entity entity) noexcept {
    if (extra_targets_.erase(entity.packed()) > 0u) {
        sync_tracked_bytes();
    }
}

bool AiSystem::report_sound_stimulus(Vec3 position,
                                     float loudness,
                                     ecs::Entity source,
                                     std::string_view tag,
                                     uint32_t team_id) {
    return perception_.report_sound_stimulus(position, loudness, source, tag, team_id);
}

void AiSystem::update(ecs::World& world,
                      physics::PhysicsWorld* physics,
                      nav::CrowdManager* crowd,
                      float fixed_dt) {
    const float safe_dt = std::isfinite(fixed_dt) ? std::max(fixed_dt, 0.0f) : 0.0f;
    if (agents_.empty()) {
        perception_.clear_pending_sounds();
        return;
    }

    // 1. Collect perceivable targets deterministically:
    //    explicitly registered targets take precedence over auto-detected CharacterController defaults.
    std::vector<PerceivableTarget> targets;
    std::unordered_set<uint64_t> seen_targets;

    for (const auto& [ek, rt] : extra_targets_) {
        (void)ek;
        if (!world.is_alive(rt.entity) || !seen_targets.insert(rt.entity.packed()).second) {
            continue;
        }
        if (const auto* tf = world.get<ecs::TransformComponent>(rt.entity)) {
            targets.push_back(PerceivableTarget{rt.entity, Vec3(tf->position), 0.9f, rt.team_id, rt.threat_multiplier});
        }
    }

    world.each<ecs::TransformComponent, ecs::CharacterControllerComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::CharacterControllerComponent&) {
            if (seen_targets.insert(e.packed()).second) {
                uint32_t tid = 0u; // Default player team = 0
                if (const auto* ai = world.get<ecs::AiAgentComponent>(e)) {
                    tid = ai->team_id;
                }
                targets.push_back(PerceivableTarget{e, Vec3(tf.position), 0.9f, tid, 1.0f});
            }
        });
    std::sort(targets.begin(), targets.end(), [&world](const PerceivableTarget& a, const PerceivableTarget& b) {
        return canonical_key_less(make_canonical_entity_key(&world, a.entity),
                                  make_canonical_entity_key(&world, b.entity));
    });

    // 2. Build PerceptionAgentViews in canonical persistent-ID/name order & update facing
    std::vector<AiAgentRuntime*> sorted_agents;
    sorted_agents.reserve(agents_.size());
    for (auto& [ek, agent] : agents_) {
        (void)ek;
        sorted_agents.push_back(&agent);
    }
    std::sort(sorted_agents.begin(), sorted_agents.end(),
              [&world](const AiAgentRuntime* a, const AiAgentRuntime* b) {
                  return canonical_key_less(make_canonical_entity_key(&world, a->entity),
                                            make_canonical_entity_key(&world, b->entity));
              });

    std::vector<PerceptionAgentView> agent_views;
    agent_views.reserve(sorted_agents.size());

    for (AiAgentRuntime* agent_ptr : sorted_agents) {
        AiAgentRuntime& agent = *agent_ptr;
        if (!world.is_alive(agent.entity)) continue;
        const auto* comp = world.get<ecs::AiAgentComponent>(agent.entity);
        const auto* tf = world.get<ecs::TransformComponent>(agent.entity);
        if (!tf) continue;

        if (const auto* na = world.get<ecs::NavAgentComponent>(agent.entity);
            na && na->agent_handle != nav::kInvalidCrowdAgent &&
            agent.crowd_handle == nav::kInvalidCrowdAgent) {
            agent.crowd_handle = na->agent_handle;
        }

        agent.facing = derive_entity_forward(world, agent.entity, crowd, agent.crowd_handle, agent.facing);

        PerceptionAgentView pv{};
        pv.entity = agent.entity;
        pv.position = Vec3(tf->position);
        pv.forward = agent.facing;
        if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(agent.entity)) {
            pv.ignore_body = rb->body_handle;
        }
        if (comp) {
            pv.config.sight_range = comp->sight_range;
            pv.config.fov_deg = comp->fov_deg;
            pv.config.eye_height = comp->eye_height;
            pv.config.hearing_range = comp->hearing_range;
            pv.config.hearing_threshold = comp->hearing_threshold;
            pv.config.memory_duration_sec = comp->memory_duration_sec;
            pv.config.los_collision_mask = comp->los_collision_mask;
            pv.config.team_id = comp->team_id;
            pv.enabled = comp->enabled;
        } else {
            pv.enabled = true;
        }
        agent_views.push_back(pv);
    }

    // 3. Evaluate Sight + Hearing + Memory decay + Threat ranking
    perception_.update(agent_views, targets, physics, safe_dt);

    // 4. Sync Perception -> Blackboard, seed patrol waypoints if needed, and tick Behavior Trees
    for (AiAgentRuntime* agent_ptr : sorted_agents) {
        AiAgentRuntime& agent = *agent_ptr;
        if (!world.is_alive(agent.entity)) continue;
        const auto* comp = world.get<ecs::AiAgentComponent>(agent.entity);
        if (comp && !comp->enabled) continue;

        if (comp && comp->has_patrol && !agent.patrol_initialized) {
            if (!agent.blackboard.has("patrol_a")) {
                (void)agent.blackboard.set_vec3("patrol_a", Vec3(comp->patrol_a));
            }
            if (!agent.blackboard.has("patrol_b")) {
                (void)agent.blackboard.set_vec3("patrol_b", Vec3(comp->patrol_b));
            }
            agent.patrol_initialized = true;
        }

        perception_.write_to_blackboard(agent.entity, agent.blackboard);

        if (!agent.bt.is_valid()) continue;

        BtTickContext tctx{};
        tctx.agent = agent.entity;
        tctx.world = &world;
        tctx.physics = physics;
        tctx.crowd = crowd;
        tctx.crowd_handle = agent.crowd_handle;
        tctx.controller = agent.controller;
        tctx.blackboard = &agent.blackboard;
        tctx.perception = &perception_;
        tctx.leaf_registry = &leaf_registry_;
        tctx.team_id = comp ? comp->team_id : 1u;
        tctx.on_emit_sound = on_emit_sound_;
        tctx.on_set_anim_param = on_set_anim_param_;

        (void)agent.bt.tick(safe_dt, tctx);
        ++total_ticks_;
    }

    sync_tracked_bytes();
}

void AiSystem::capture_agent_save_state(ecs::Entity entity,
                                        scene::SaveAiAgentState& io_state,
                                        const Blackboard::EntityToPersistentFn& to_id) const {
    const auto* agent = get_agent(entity);
    if (!agent) return;
    io_state.bt_asset_id = agent->bt_asset_id;
    io_state.has_facing = true;
    io_state.facing = agent->facing.to_float3();
    agent->blackboard.to_save_entries(io_state.blackboard, to_id);
    agent->bt.capture_memory(io_state.bt_memory);
    perception_.capture_memories(entity, io_state.memories, to_id);
}

Status AiSystem::restore_agent_save_state(ecs::Entity entity,
                                          const scene::SaveAiAgentState& state,
                                          const Blackboard::PersistentToEntityFn& from_id) {
    if (!entity.is_valid()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Cannot restore AI agent state onto invalid entity"));
    }
    auto it = agents_.find(entity.packed());
    if (it == agents_.end()) {
        if (state.bt_asset_id != 0u && has_behavior_tree(state.bt_asset_id)) {
            if (auto bst = bind_agent(entity, state.bt_asset_id); !bst) {
                return bst;
            }
            it = agents_.find(entity.packed());
        } else {
            AiAgentRuntime& rt = agents_[entity.packed()];
            rt.entity = entity;
            rt.bt_asset_id = state.bt_asset_id;
            it = agents_.find(entity.packed());
        }
    }
    if (it == agents_.end()) {
        return std::unexpected(make_error(
            ErrorCode::Internal, "Missing AI agent runtime after bind during restore"));
    }

    AiAgentRuntime& agent = it->second;
    if (state.has_facing) {
        const Vec3 f(state.facing);
        const float fl2 = dot(f, f);
        if (std::isfinite(fl2) && fl2 > 1e-8f) {
            agent.facing = (std::abs(fl2 - 1.0f) > 1e-3f) ? (f * (1.0f / std::sqrt(fl2))) : f;
        }
    }
    agent.blackboard.from_save_entries(state.blackboard, from_id);
    if (agent.bt.is_valid()) {
        agent.bt.restore_memory(state.bt_memory);
    }
    perception_.restore_memories(entity, state.memories, from_id);
    agent.patrol_initialized = agent.blackboard.has("patrol_a") || agent.blackboard.has("patrol_b");
    sync_tracked_bytes();
    return {};
}

AiSystemStats AiSystem::stats() const noexcept {
    return AiSystemStats{
        agents_.size(),
        alerted_agent_count(),
        perception_.total_stimuli_processed(),
        total_ticks_
    };
}

size_t AiSystem::alerted_agent_count() const noexcept {
    size_t count = 0u;
    for (const auto& [ek, agent] : agents_) {
        (void)ek;
        if (agent.blackboard.get_bool("has_target").value_or(false)) {
            ++count;
        }
    }
    return count;
}

uint64_t AiSystem::compute_state_hash(const ecs::World* world) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, rng_seed_);
    h = hash_u64(h, rng_state_);
    h = hash_u64(h, static_cast<uint64_t>(agents_.size()));

    struct AgentHashItem {
        CanonicalEntityKey key{};
        const AiAgentRuntime* agent = nullptr;
    };
    std::vector<AgentHashItem> items;
    try {
        items.reserve(agents_.size());
        for (const auto& [ek, agent] : agents_) {
            (void)ek;
            items.push_back(AgentHashItem{make_canonical_entity_key(world, agent.entity), &agent});
        }
        std::sort(items.begin(), items.end(),
                  [](const AgentHashItem& a, const AgentHashItem& b) noexcept {
                      return canonical_key_less(a.key, b.key);
                  });
    } catch (...) {
        for (const auto& [ek, agent] : agents_) {
            h = hash_u64(h, ek);
            h = hash_f32(h, agent.facing.x);
            h = hash_f32(h, agent.facing.y);
            h = hash_f32(h, agent.facing.z);
            h = hash_u64(h, agent.blackboard.compute_hash(world));
            h = hash_u64(h, agent.bt.compute_state_hash());
        }
        h = hash_u64(h, perception_.compute_state_hash(world));
        return (h == 0u) ? 1u : h;
    }

    for (const AgentHashItem& item : items) {
        if (item.key.has_pid) {
            h = hash_u64(h, 1ULL);
            h = hash_u64(h, item.key.pid_hi);
            h = hash_u64(h, item.key.pid_lo);
        } else if (item.key.has_name) {
            h = hash_u64(h, 2ULL);
            h = hash_u64(h, static_cast<uint64_t>(item.key.name.size()));
            h = hash_bytes(item.key.name.data(), item.key.name.size(), h);
        } else {
            h = hash_u64(h, 3ULL);
            h = hash_u64(h, item.key.packed);
        }
        h = hash_f32(h, item.agent->facing.x);
        h = hash_f32(h, item.agent->facing.y);
        h = hash_f32(h, item.agent->facing.z);
        h = hash_u64(h, item.agent->blackboard.compute_hash(world));
        h = hash_u64(h, item.agent->bt.compute_state_hash());
    }
    h = hash_u64(h, perception_.compute_state_hash(world));
    return (h == 0u) ? 1u : h;
}

} // namespace stratum::ai
