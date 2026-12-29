#include "stratum/ai/perception.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stratum::ai {

namespace {

constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;

bool is_finite_v3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

uint64_t hash_u64(uint64_t seed, uint64_t v) noexcept {
    return hash_bytes(&v, sizeof(v), seed);
}

uint64_t hash_f32(uint64_t seed, float v) noexcept {
    const float norm = (v == 0.0f) ? 0.0f : v;
    uint32_t bits = 0u;
    std::memcpy(&bits, &norm, sizeof(bits));
    return hash_bytes(&bits, sizeof(bits), seed);
}

float compute_threat_score(const PerceivedStimulus& s,
                           float memory_duration_sec,
                           float threat_multiplier) noexcept {
    const float kind_weight = (s.kind == StimulusKind::Sight) ? 1.5f : 1.0f;
    const float recency = (memory_duration_sec > 1e-4f)
        ? std::clamp(1.0f - (s.age_sec / memory_duration_sec), 0.0f, 1.0f)
        : (s.currently_sensed ? 1.0f : 0.0f);
    return std::max(0.0f, s.strength * kind_weight * recency * std::max(threat_multiplier, 0.0f));
}

bool threat_higher(const PerceivedStimulus& a, const PerceivedStimulus& b) noexcept {
    if (std::abs(a.threat_score - b.threat_score) > 1e-5f) {
        return a.threat_score > b.threat_score;
    }
    if (a.currently_sensed != b.currently_sensed) {
        return a.currently_sensed;
    }
    if (a.kind != b.kind) {
        return a.kind == StimulusKind::Sight;
    }
    return a.target.packed() < b.target.packed();
}

} // namespace

PerceptionSystem::~PerceptionSystem() {
    release_tracked_bytes();
}

void PerceptionSystem::clear() noexcept {
    pending_sounds_.clear();
    agent_memories_.clear();
    total_stimuli_processed_ = 0u;
    release_tracked_bytes();
}

void PerceptionSystem::clear_pending_sounds() noexcept {
    if (!pending_sounds_.empty()) {
        pending_sounds_.clear();
        sync_tracked_bytes();
    }
}

void PerceptionSystem::sync_tracked_bytes() noexcept {
    size_t total = pending_sounds_.capacity() * sizeof(SoundStimulus);
    for (const SoundStimulus& s : pending_sounds_) {
        total += s.tag.capacity();
    }
    for (const auto& [k, ml] : agent_memories_) {
        (void)k;
        total += sizeof(std::pair<const uint64_t, AgentMemoryList>) +
                 ml.items.capacity() * sizeof(PerceivedStimulus);
    }
    if (total > tracked_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::AI, total - tracked_bytes_);
    } else if (tracked_bytes_ > total) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_ - total);
    }
    tracked_bytes_ = total;
}

void PerceptionSystem::release_tracked_bytes() noexcept {
    if (tracked_bytes_ > 0u) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_);
        tracked_bytes_ = 0u;
    }
}

bool PerceptionSystem::report_sound_stimulus(Vec3 position,
                                             float loudness,
                                             ecs::Entity source,
                                             std::string_view tag,
                                             uint32_t team_id) {
    if (!is_finite_v3(position) || !std::isfinite(loudness) || loudness <= 0.0f) {
        return false;
    }
    pending_sounds_.push_back(SoundStimulus{
        position, loudness, source, team_id, std::string(tag)
    });
    sync_tracked_bytes();
    return true;
}

bool PerceptionSystem::test_sight_los(const PerceptionAgentView& agent,
                                      const PerceivableTarget& target,
                                      const physics::PhysicsWorld* physics,
                                      float* out_strength) noexcept {
    if (!agent.enabled || agent.config.sight_range <= 1e-4f || agent.config.fov_deg <= 0.0f) {
        return false;
    }
    if (target.entity.is_valid() && target.entity == agent.entity) {
        return false;
    }
    if (target.team_id == agent.config.team_id) {
        return false;
    }

    const Vec3 eye = agent.position + Vec3(0.0f, agent.config.eye_height, 0.0f);
    const Vec3 aim = target.position + Vec3(0.0f, target.target_height_offset, 0.0f);
    const Vec3 delta = aim - eye;
    const float dist = length(delta);
    if (!std::isfinite(dist) || dist > agent.config.sight_range) {
        return false;
    }

    const Vec3 dir = (dist > 1e-5f) ? (delta * (1.0f / dist)) : Vec3(0.0f, 0.0f, 1.0f);
    if (agent.config.fov_deg < 359.5f && dist > 1e-4f) {
        Vec3 fwd = agent.forward;
        fwd.y = 0.0f;
        const float fl = length(fwd);
        if (fl > 1e-5f) {
            fwd = fwd * (1.0f / fl);
            Vec3 flat_dir = Vec3(delta.x, 0.0f, delta.z);
            const float fdl = length(flat_dir);
            if (fdl > 1e-5f) {
                flat_dir = flat_dir * (1.0f / fdl);
                const float cos_half = std::cos(0.5f * agent.config.fov_deg * kDegToRad);
                if (dot(fwd, flat_dir) < cos_half) {
                    return false;
                }
            }
        }
    }

    // Real PhysicsWorld filtered Line-of-Sight raycast (solid walls/obstacles occlude sight!)
    if (physics != nullptr && dist > 1e-3f && agent.config.los_collision_mask != 0u) {
        physics::QueryFilter qf{};
        qf.layer_mask = agent.config.los_collision_mask;
        qf.include_triggers = false;
        qf.ignore_body = agent.ignore_body;
        const physics::RaycastHit hit = physics->raycast(eye, dir, dist, qf);
        if (hit.hit && hit.entity != target.entity && hit.distance < dist - 0.15f) {
            return false;
        }
    }

    if (out_strength) {
        const float dist_factor = std::clamp(1.0f - (dist / std::max(agent.config.sight_range, 1e-4f)) * 0.65f, 0.15f, 1.0f);
        *out_strength = dist_factor;
    }
    return true;
}

bool PerceptionSystem::test_hearing(const PerceptionAgentView& agent,
                                    const SoundStimulus& stim,
                                    float* out_strength) noexcept {
    if (!agent.enabled || agent.config.hearing_range <= 1e-4f || stim.loudness <= 0.0f) {
        return false;
    }
    if (stim.source.is_valid() && stim.source == agent.entity) {
        return false;
    }
    if (stim.team_id == agent.config.team_id) {
        return false;
    }
    const float dist = length(stim.position - agent.position);
    if (!std::isfinite(dist) || dist > agent.config.hearing_range) {
        return false;
    }
    const float atten = std::clamp(1.0f - (dist / std::max(agent.config.hearing_range, 1e-4f)), 0.0f, 1.0f);
    const float perceived = stim.loudness * atten;
    if (perceived < agent.config.hearing_threshold) {
        return false;
    }
    if (out_strength) {
        *out_strength = perceived;
    }
    return true;
}

void PerceptionSystem::update(std::span<const PerceptionAgentView> agents,
                              std::span<const PerceivableTarget> targets,
                              const physics::PhysicsWorld* physics,
                              float fixed_dt) {
    const float safe_dt = std::isfinite(fixed_dt) ? std::max(fixed_dt, 0.0f) : 0.0f;

    // Sort indices by agent entity packed ID for 100% deterministic evaluation order
    std::vector<size_t> order(agents.size());
    for (size_t i = 0; i < agents.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return agents[a].entity.packed() < agents[b].entity.packed();
    });

    for (size_t idx : order) {
        const PerceptionAgentView& av = agents[idx];
        if (!av.entity.is_valid()) continue;

        AgentMemoryList& mlist = agent_memories_[av.entity.packed()];
        if (!av.enabled) {
            mlist.items.clear();
            continue;
        }

        // 1. Age existing memories & mark not-currently-sensed
        for (PerceivedStimulus& ps : mlist.items) {
            ps.age_sec += safe_dt;
            ps.currently_sensed = false;
        }

        auto upsert = [&](ecs::Entity tgt, Vec3 pos, StimulusKind kind, float strength, float mult) {
            ++total_stimuli_processed_;
            PerceivedStimulus* found = nullptr;
            for (PerceivedStimulus& ps : mlist.items) {
                if (tgt.is_valid() && ps.target == tgt) {
                    found = &ps;
                    break;
                }
                if (!tgt.is_valid() && !ps.target.is_valid() && ps.kind == kind) {
                    found = &ps;
                    break;
                }
            }
            if (found) {
                const float next_mult = (kind == StimulusKind::Sight)
                    ? std::max(mult, 0.0f)
                    : std::max(found->threat_multiplier, std::max(mult, 0.0f));
                // Sight always supersedes hearing on the same tick; otherwise refresh position/age
                if (kind == StimulusKind::Sight || !found->currently_sensed || strength >= found->strength) {
                    found->last_known_pos = pos;
                    found->kind = kind;
                    found->strength = strength;
                    found->threat_multiplier = next_mult;
                    found->age_sec = 0.0f;
                    found->currently_sensed = true;
                    found->threat_score = compute_threat_score(*found, av.config.memory_duration_sec, found->threat_multiplier);
                }
            } else {
                PerceivedStimulus ps{};
                ps.target = tgt;
                ps.last_known_pos = pos;
                ps.kind = kind;
                ps.strength = strength;
                ps.threat_multiplier = std::max(mult, 0.0f);
                ps.age_sec = 0.0f;
                ps.currently_sensed = true;
                ps.threat_score = compute_threat_score(ps, av.config.memory_duration_sec, ps.threat_multiplier);
                mlist.items.push_back(ps);
            }
        };

        // 2. Evaluate Sight against perceivable targets
        for (const PerceivableTarget& t : targets) {
            float str = 0.0f;
            if (test_sight_los(av, t, physics, &str)) {
                upsert(t.entity, t.position, StimulusKind::Sight, str, t.threat_multiplier);
            }
        }

        // 3. Evaluate Hearing against pending sound stimuli
        for (const SoundStimulus& stim : pending_sounds_) {
            float str = 0.0f;
            if (test_hearing(av, stim, &str)) {
                upsert(stim.source, stim.position, StimulusKind::Hearing, str, 1.0f);
            }
        }

        // 4. Prune decayed memories & recompute priority threat scores
        const float max_age = std::max(av.config.memory_duration_sec, 0.0f);
        mlist.items.erase(
            std::remove_if(mlist.items.begin(), mlist.items.end(), [&](const PerceivedStimulus& ps) {
                if (ps.currently_sensed) return false;
                return (max_age <= 1e-6f) || (ps.age_sec >= max_age);
            }),
            mlist.items.end());

        for (PerceivedStimulus& ps : mlist.items) {
            if (!ps.currently_sensed) {
                ps.threat_score = compute_threat_score(ps, max_age, ps.threat_multiplier);
            }
        }
        std::sort(mlist.items.begin(), mlist.items.end(), threat_higher);
    }

    pending_sounds_.clear();
    sync_tracked_bytes();
}

void PerceptionSystem::write_to_blackboard(ecs::Entity agent, Blackboard& bb) const {
    const auto top = highest_threat(agent);
    if (top) {
        (void)bb.set_bool("has_target", true);
        (void)bb.set_vec3("target_pos", top->last_known_pos);
        if (top->target.is_valid()) {
            (void)bb.set_entity("target_entity", top->target);
        } else {
            (void)bb.erase("target_entity");
        }
        (void)bb.set_float("threat_level", top->threat_score);
        (void)bb.set_string("last_stimulus_kind", stimulus_kind_name(top->kind));
    } else {
        (void)bb.set_bool("has_target", false);
        (void)bb.set_float("threat_level", 0.0f);
        (void)bb.set_string("last_stimulus_kind", "none");
        (void)bb.erase("target_entity");
    }
}

std::span<const PerceivedStimulus> PerceptionSystem::memories(ecs::Entity agent) const noexcept {
    auto it = agent_memories_.find(agent.packed());
    if (it == agent_memories_.end()) return {};
    return it->second.items;
}

std::optional<PerceivedStimulus> PerceptionSystem::highest_threat(ecs::Entity agent) const noexcept {
    const auto sp = memories(agent);
    if (sp.empty()) return std::nullopt;
    return sp.front();
}

bool PerceptionSystem::has_active_threat(ecs::Entity agent) const noexcept {
    return !memories(agent).empty();
}

size_t PerceptionSystem::alerted_agent_count() const noexcept {
    size_t n = 0u;
    for (const auto& [k, ml] : agent_memories_) {
        (void)k;
        if (!ml.items.empty()) ++n;
    }
    return n;
}

void PerceptionSystem::remove_agent(ecs::Entity agent) noexcept {
    if (agent_memories_.erase(agent.packed()) > 0u) {
        sync_tracked_bytes();
    }
}

void PerceptionSystem::capture_memories(ecs::Entity agent,
                                        std::vector<scene::SavePerceivedStimulus>& out,
                                        const Blackboard::EntityToPersistentFn& to_id) const {
    out.clear();
    const auto sp = memories(agent);
    out.reserve(sp.size());
    for (const PerceivedStimulus& ps : sp) {
        scene::SavePerceivedStimulus sm{};
        if (ps.target.is_valid() && to_id) {
            sm.target_id = to_id(ps.target);
        }
        sm.last_known_pos = ps.last_known_pos.to_float3();
        sm.kind = static_cast<uint8_t>(ps.kind);
        sm.strength = ps.strength;
        sm.threat_multiplier = ps.threat_multiplier;
        sm.threat_score = ps.threat_score;
        sm.age_sec = ps.age_sec;
        sm.currently_sensed = ps.currently_sensed;
        out.push_back(sm);
    }
}

void PerceptionSystem::restore_memories(ecs::Entity agent,
                                        const std::vector<scene::SavePerceivedStimulus>& saved,
                                        const Blackboard::PersistentToEntityFn& from_id) {
    if (!agent.is_valid()) return;
    AgentMemoryList& ml = agent_memories_[agent.packed()];
    ml.items.clear();
    ml.items.reserve(saved.size());
    for (const scene::SavePerceivedStimulus& sm : saved) {
        PerceivedStimulus ps{};
        if (sm.target_id.is_valid() && from_id) {
            ps.target = from_id(sm.target_id);
        }
        ps.last_known_pos = Vec3(sm.last_known_pos);
        ps.kind = (sm.kind == 1u) ? StimulusKind::Hearing : StimulusKind::Sight;
        ps.strength = std::max(0.0f, sm.strength);
        ps.threat_multiplier = std::max(0.0f, sm.threat_multiplier);
        ps.threat_score = std::max(0.0f, sm.threat_score);
        ps.age_sec = std::max(0.0f, sm.age_sec);
        ps.currently_sensed = sm.currently_sensed;
        ml.items.push_back(ps);
    }
    std::sort(ml.items.begin(), ml.items.end(), threat_higher);
    sync_tracked_bytes();
}

void PerceptionSystem::capture_pending_sounds(std::vector<PendingSoundSnapshot>& out,
                                              const Blackboard::EntityToPersistentFn& to_id) const {
    out.clear();
    out.reserve(pending_sounds_.size());
    for (const SoundStimulus& s : pending_sounds_) {
        PendingSoundSnapshot ps{};
        ps.position = s.position.to_float3();
        ps.loudness = s.loudness;
        if (s.source.is_valid() && to_id) {
            ps.source_id = to_id(s.source);
        }
        ps.team_id = s.team_id;
        ps.tag = s.tag;
        out.push_back(std::move(ps));
    }
}

void PerceptionSystem::restore_pending_sounds(std::span<const PendingSoundSnapshot> saved,
                                              const Blackboard::PersistentToEntityFn& from_id) {
    pending_sounds_.clear();
    pending_sounds_.reserve(saved.size());
    for (const PendingSoundSnapshot& ps : saved) {
        if (!std::isfinite(ps.position.x) || !std::isfinite(ps.position.y) || !std::isfinite(ps.position.z) ||
            !std::isfinite(ps.loudness) || ps.loudness <= 0.0f) {
            continue;
        }
        SoundStimulus s{};
        s.position = Vec3(ps.position);
        s.loudness = ps.loudness;
        if (ps.source_id.is_valid() && from_id) {
            s.source = from_id(ps.source_id);
        }
        s.team_id = ps.team_id;
        s.tag = ps.tag;
        pending_sounds_.push_back(std::move(s));
    }
    sync_tracked_bytes();
}

uint64_t PerceptionSystem::compute_state_hash(const ecs::World* world) const noexcept {
    auto mix_str = [](uint64_t h, std::string_view sv) noexcept {
        h = hash_u64(h, static_cast<uint64_t>(sv.size()));
        if (!sv.empty()) {
            h = hash_bytes(sv.data(), sv.size(), h);
        }
        return h;
    };
    auto mix_entity = [&](uint64_t h, ecs::Entity ent) noexcept -> uint64_t {
        if (!ent.is_valid()) {
            return hash_u64(h, 0ULL);
        }
        if (world != nullptr && world->is_alive(ent)) {
            if (const auto* pid = world->get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                h = hash_u64(h, 1ULL);
                h = hash_u64(h, pid->hi);
                return hash_u64(h, pid->lo);
            }
            if (const auto* nc = world->get<ecs::NameComponent>(ent); nc && !nc->view().empty()) {
                uint64_t dhi = 0ULL;
                uint64_t dlo = 0ULL;
                derive_dynamic_persistent_id(nc->view(), dhi, dlo);
                h = hash_u64(h, 1ULL);
                h = hash_u64(h, dhi);
                return hash_u64(h, dlo);
            }
        }
        h = hash_u64(h, 3ULL);
        return hash_u64(h, ent.packed());
    };

    uint64_t h = kFnv1a64OffsetBasis;
    try {
        struct AgentMemEntry {
            uint8_t id_kind = 2u;
            uint64_t pid_hi = 0ULL;
            uint64_t pid_lo = 0ULL;
            std::string_view name;
            uint64_t ek = 0ULL;
            const AgentMemoryList* ml = nullptr;
        };
        std::vector<AgentMemEntry> entries;
        entries.reserve(agent_memories_.size());
        for (const auto& [ek, ml] : agent_memories_) {
            AgentMemEntry e{};
            e.ek = ek;
            e.ml = &ml;
            if (world != nullptr) {
                const ecs::Entity ent{
                    static_cast<uint32_t>(ek & 0xFFFFFFFFULL),
                    static_cast<uint32_t>(ek >> 32u)
                };
                if (world->is_alive(ent)) {
                    if (const auto* pid = world->get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                        e.id_kind = 0u;
                        e.pid_hi = pid->hi;
                        e.pid_lo = pid->lo;
                    } else if (const auto* nc = world->get<ecs::NameComponent>(ent); nc && !nc->view().empty()) {
                        e.id_kind = 0u;
                        derive_dynamic_persistent_id(nc->view(), e.pid_hi, e.pid_lo);
                    }
                }
            }
            entries.push_back(e);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const AgentMemEntry& a, const AgentMemEntry& b) noexcept {
                      if (a.id_kind != b.id_kind) return a.id_kind < b.id_kind;
                      if (a.id_kind == 0u) {
                          if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                          if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                      } else if (a.id_kind == 1u) {
                          if (a.name != b.name) return a.name < b.name;
                      }
                      return a.ek < b.ek;
                  });

        h = hash_u64(h, static_cast<uint64_t>(entries.size()));
        for (const AgentMemEntry& e : entries) {
            h = hash_u64(h, static_cast<uint64_t>(e.id_kind));
            if (e.id_kind == 0u) {
                h = hash_u64(h, e.pid_hi);
                h = hash_u64(h, e.pid_lo);
            } else if (e.id_kind == 1u) {
                h = mix_str(h, e.name);
            } else {
                h = hash_u64(h, e.ek);
            }
            h = hash_u64(h, static_cast<uint64_t>(e.ml->items.size()));
            for (const PerceivedStimulus& ps : e.ml->items) {
                h = mix_entity(h, ps.target);
                h = hash_f32(h, ps.last_known_pos.x);
                h = hash_f32(h, ps.last_known_pos.y);
                h = hash_f32(h, ps.last_known_pos.z);
                h = hash_u64(h, static_cast<uint64_t>(ps.kind));
                h = hash_f32(h, ps.strength);
                h = hash_f32(h, ps.threat_multiplier);
                h = hash_f32(h, ps.threat_score);
                h = hash_f32(h, ps.age_sec);
                h = hash_u64(h, ps.currently_sensed ? 1u : 0u);
            }
        }

        h = hash_u64(h, static_cast<uint64_t>(pending_sounds_.size()));
        for (const SoundStimulus& s : pending_sounds_) {
            h = hash_f32(h, s.position.x);
            h = hash_f32(h, s.position.y);
            h = hash_f32(h, s.position.z);
            h = hash_f32(h, s.loudness);
            h = mix_entity(h, s.source);
            h = hash_u64(h, static_cast<uint64_t>(s.team_id));
            h = mix_str(h, s.tag);
        }
    } catch (...) {
    }
    return (h == 0u) ? 1u : h;
}

std::string_view stimulus_kind_name(StimulusKind kind) noexcept {
    switch (kind) {
        case StimulusKind::Sight:   return "sight";
        case StimulusKind::Hearing: return "hearing";
    }
    return "sight";
}

} // namespace stratum::ai
