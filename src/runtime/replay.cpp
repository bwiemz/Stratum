#include "stratum/runtime/replay.hpp"
#include "stratum/ai/ai_system.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/runtime/sequence_player.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/scene_migration.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/world/destruction.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace stratum::runtime {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline void fnv_mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnvPrime;
}

inline void fnv_mix_u32(uint64_t& h, uint32_t v) noexcept {
    for (int s = 0; s < 32; s += 8) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (int s = 0; s < 64; s += 8) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_f32(uint64_t& h, float v) noexcept {
    if (v == 0.0f) {
        v = 0.0f; // Canonicalize -0.0f to +0.0f
    }
    fnv_mix_u32(h, std::bit_cast<uint32_t>(v));
}

inline void fnv_mix_bytes(uint64_t& h, const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) {
        fnv_mix_u8(h, p[i]);
    }
}

void write_u8(std::vector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

void write_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void write_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void write_u64_le(std::vector<uint8_t>& out, uint64_t v) {
    for (int s = 0; s < 64; s += 8) {
        out.push_back(static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

void write_f32_le(std::vector<uint8_t>& out, float v) {
    write_u32_le(out, std::bit_cast<uint32_t>(v));
}

void write_f64_le(std::vector<uint8_t>& out, double v) {
    write_u64_le(out, std::bit_cast<uint64_t>(v));
}

struct ByteReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    [[nodiscard]] bool read_bytes(void* dst, size_t n) noexcept {
        if (n > size - pos) {
            return false;
        }
        std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }

    [[nodiscard]] bool read_u8(uint8_t& out) noexcept {
        if (pos >= size) {
            return false;
        }
        out = data[pos++];
        return true;
    }

    [[nodiscard]] bool read_u16_le(uint16_t& out) noexcept {
        if (2u > size - pos) {
            return false;
        }
        out = static_cast<uint16_t>(
            static_cast<uint16_t>(data[pos]) |
            (static_cast<uint16_t>(data[pos + 1]) << 8u));
        pos += 2u;
        return true;
    }

    [[nodiscard]] bool read_u32_le(uint32_t& out) noexcept {
        if (4u > size - pos) {
            return false;
        }
        out = static_cast<uint32_t>(data[pos]) |
              (static_cast<uint32_t>(data[pos + 1]) << 8) |
              (static_cast<uint32_t>(data[pos + 2]) << 16) |
              (static_cast<uint32_t>(data[pos + 3]) << 24);
        pos += 4u;
        return true;
    }

    [[nodiscard]] bool read_u64_le(uint64_t& out) noexcept {
        if (8u > size - pos) {
            return false;
        }
        out = 0;
        for (size_t i = 0; i < 8u; ++i) {
            out |= static_cast<uint64_t>(data[pos + i]) << (i * 8u);
        }
        pos += 8u;
        return true;
    }

    [[nodiscard]] bool read_f32_le(float& out) noexcept {
        uint32_t bits = 0;
        if (!read_u32_le(bits)) {
            return false;
        }
        out = std::bit_cast<float>(bits);
        return true;
    }

    [[nodiscard]] bool read_f64_le(double& out) noexcept {
        uint64_t bits = 0;
        if (!read_u64_le(bits)) {
            return false;
        }
        out = std::bit_cast<double>(bits);
        return true;
    }
};

constexpr size_t kHeaderBytes = 4u + 4u + 8u + 8u + 8u + 4u + 4u + 4u; // 44 bytes
constexpr size_t kTickRecordBytes =
    8u + 4u + 4u + 4u + (platform::InputSystem::kAxisCount * 4u) + 8u + 3u;
constexpr size_t kCheckpointBytes = 8u + 8u; // 16 bytes
constexpr uint32_t kMaxReplayRecords = 10u * 1000u * 1000u;

constexpr uint64_t kSubsystemTagParticles     = 0x5041525449434C45ULL; // "PARTICLE"
constexpr uint64_t kSubsystemTagAi            = 0x414953595354454DULL; // "AISYSTEM"
constexpr uint64_t kSubsystemTagScripts       = 0x534352495054564DULL; // "SCRIPTVM"
constexpr uint64_t kSubsystemTagAnim          = 0x414E494D53595354ULL; // "ANIMSYST"
constexpr uint64_t kSubsystemTagSequence      = 0x53455155454E4345ULL; // "SEQUENCE"
constexpr uint64_t kSubsystemTagCrowd         = 0x43524F57444D4752ULL; // "CROWDMGR"
constexpr uint64_t kSubsystemTagAudio         = 0x415544494F535953ULL; // "AUDIOSYS"
constexpr uint64_t kSubsystemTagUi            = 0x5549434F4E544558ULL; // "UICONTEX"
constexpr uint64_t kSubsystemTagWorldStreamer = 0x5753545245414D52ULL; // "WSTREAMR"
constexpr uint64_t kSubsystemTagClock         = 0x53494D434C4F434BULL; // "SIMCLOCK"
constexpr uint64_t kSubsystemTagInputBuffer   = 0x494E505554425546ULL; // "INPUTBUF"
constexpr uint64_t kSubsystemTagPlugins       = 0x504C5547494E5354ULL; // "PLUGINST"
constexpr uint64_t kSubsystemTagControllerVy  = 0x434356454C595354ULL; // "CCVELYST"
constexpr uint64_t kSubsystemTagPrefabSeq     = 0x5052454641425351ULL; // "PREFABSQ"

constexpr uint32_t kMaxReplayKeysPerTick = 512u;
constexpr uint32_t kMaxReplayTextBytes = 65536u;
constexpr uint32_t kMaxReplayDrivesPerTick = 4096u;
constexpr uint32_t kMaxReplayDriveNameBytes = 4096u;

std::string format_hex_u64(uint64_t value) {
    char buf[20]{};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return std::string(buf);
}

std::string format_f64_precise(double value) {
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "%.9g", value);
    return std::string(buf);
}

} // namespace

uint64_t compute_bytes_hash(std::span<const uint8_t> bytes) noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_bytes(h, bytes.data(), bytes.size());
    return h;
}

uint64_t compute_text_hash(std::string_view text) noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_bytes(h, text.data(), text.size());
    return h;
}

uint64_t compute_simulation_state_hash(const ecs::World& world,
                                       const physics::PhysicsWorld& physics) noexcept {
    struct EntityHashEntry {
        ecs::Entity entity = ecs::Entity::null();
        bool has_pid = false;
        uint64_t pid_hi = 0ULL;
        uint64_t pid_lo = 0ULL;
        bool has_name = false;
        std::string_view name;
        const ecs::TransformComponent* tf = nullptr;
        const ecs::RigidBodyDescComponent* rb = nullptr;
        const ecs::CharacterControllerComponent* cc = nullptr;
        const ecs::MeshRendererComponent* mr = nullptr;
    };

    auto make_entry = [&](ecs::Entity e) -> EntityHashEntry {
        EntityHashEntry item{};
        item.entity = e;
        if (const auto* pid = world.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
            item.has_pid = true;
            item.pid_hi = pid->hi;
            item.pid_lo = pid->lo;
        }
        if (const auto* nc = world.get<ecs::NameComponent>(e); nc && !nc->view().empty()) {
            item.has_name = true;
            item.name = nc->view();
            if (!item.has_pid) {
                // Match SaveGameData's deterministic dynamic ID derivation so named entities
                // hash identically before save and after restore_save_state assigns PersistentId.
                const scene::EntityId derived = scene::EntityId::from_path("stratum.save.dynamic", nc->view());
                item.has_pid = true;
                item.pid_hi = derived.hi;
                item.pid_lo = derived.lo;
            }
        }
        item.tf = world.get<ecs::TransformComponent>(e);
        item.rb = world.get<ecs::RigidBodyDescComponent>(e);
        item.cc = world.get<ecs::CharacterControllerComponent>(e);
        item.mr = world.get<ecs::MeshRendererComponent>(e);
        return item;
    };

    std::vector<EntityHashEntry> entries;
    entries.reserve(world.alive_count());

    world.each<ecs::TransformComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent&) {
            entries.push_back(make_entry(e));
        });

    world.each<ecs::RigidBodyDescComponent>(
        [&](ecs::Entity e, const ecs::RigidBodyDescComponent&) {
            if (world.get<ecs::TransformComponent>(e) != nullptr) {
                return; // Already collected above
            }
            entries.push_back(make_entry(e));
        });

    auto entry_less = [](const EntityHashEntry& a, const EntityHashEntry& b) noexcept {
        if (a.has_pid != b.has_pid) return a.has_pid;
        if (a.has_pid) {
            if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
            if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
        }
        if (a.has_name != b.has_name) return a.has_name;
        if (a.has_name && a.name != b.name) return a.name < b.name;
        if (a.entity.index != b.entity.index) return a.entity.index < b.entity.index;
        return a.entity.generation < b.entity.generation;
    };
    std::sort(entries.begin(), entries.end(), entry_less);

    uint64_t h = kFnvOffset;
    fnv_mix_u64(h, static_cast<uint64_t>(entries.size()));

    for (const EntityHashEntry& item : entries) {
        if (item.has_pid) {
            fnv_mix_u8(h, 2u);
            fnv_mix_u64(h, item.pid_hi);
            fnv_mix_u64(h, item.pid_lo);
        } else if (item.has_name) {
            fnv_mix_u8(h, 1u);
            fnv_mix_u64(h, static_cast<uint64_t>(item.name.size()));
            fnv_mix_bytes(h, item.name.data(), item.name.size());
        } else {
            fnv_mix_u8(h, 0u);
            fnv_mix_u32(h, item.entity.index);
            fnv_mix_u32(h, item.entity.generation);
        }

        fnv_mix_u8(h, item.tf ? 1u : 0u);
        if (item.tf) {
            fnv_mix_f32(h, item.tf->position.x);
            fnv_mix_f32(h, item.tf->position.y);
            fnv_mix_f32(h, item.tf->position.z);
            fnv_mix_f32(h, item.tf->rotation.x);
            fnv_mix_f32(h, item.tf->rotation.y);
            fnv_mix_f32(h, item.tf->rotation.z);
            fnv_mix_f32(h, item.tf->rotation.w);
            fnv_mix_f32(h, item.tf->scale.x);
            fnv_mix_f32(h, item.tf->scale.y);
            fnv_mix_f32(h, item.tf->scale.z);
        }

        fnv_mix_u8(h, item.rb ? 1u : 0u);
        if (item.rb) {
            fnv_mix_u8(h, static_cast<uint8_t>(item.rb->type));
            fnv_mix_f32(h, item.rb->linear_velocity.x);
            fnv_mix_f32(h, item.rb->linear_velocity.y);
            fnv_mix_f32(h, item.rb->linear_velocity.z);
            fnv_mix_f32(h, item.rb->angular_velocity.x);
            fnv_mix_f32(h, item.rb->angular_velocity.y);
            fnv_mix_f32(h, item.rb->angular_velocity.z);

            const bool valid_body = physics.is_valid_body(item.rb->body_handle);
            fnv_mix_u8(h, valid_body ? 1u : 0u);
            if (valid_body) {
                const Vec3 pos = physics.body_position(item.rb->body_handle);
                const Quat rot = physics.body_rotation(item.rb->body_handle);
                const Vec3 lv = physics.body_linear_velocity(item.rb->body_handle);
                const Vec3 av = physics.body_angular_velocity(item.rb->body_handle);
                fnv_mix_f32(h, pos.x);
                fnv_mix_f32(h, pos.y);
                fnv_mix_f32(h, pos.z);
                fnv_mix_f32(h, rot.x);
                fnv_mix_f32(h, rot.y);
                fnv_mix_f32(h, rot.z);
                fnv_mix_f32(h, rot.w);
                fnv_mix_f32(h, lv.x);
                fnv_mix_f32(h, lv.y);
                fnv_mix_f32(h, lv.z);
                fnv_mix_f32(h, av.x);
                fnv_mix_f32(h, av.y);
                fnv_mix_f32(h, av.z);
                fnv_mix_u8(h, physics.is_sleeping(item.rb->body_handle) ? 1u : 0u);
            }
        }

        fnv_mix_u8(h, item.cc ? 1u : 0u);
        if (item.cc) {
            fnv_mix_u8(h, item.cc->grounded ? 1u : 0u);
            fnv_mix_u8(h, item.cc->hit_ceiling ? 1u : 0u);
            fnv_mix_u8(h, item.cc->hit_wall ? 1u : 0u);
            fnv_mix_u8(h, item.cc->stepped_up ? 1u : 0u);
            fnv_mix_f32(h, item.cc->velocity.x);
            fnv_mix_f32(h, item.cc->velocity.y);
            fnv_mix_f32(h, item.cc->velocity.z);
            fnv_mix_f32(h, item.cc->ground_normal.x);
            fnv_mix_f32(h, item.cc->ground_normal.y);
            fnv_mix_f32(h, item.cc->ground_normal.z);
        }

        fnv_mix_u8(h, item.mr ? 1u : 0u);
        if (item.mr) {
            fnv_mix_u8(h, item.mr->visible ? 1u : 0u);
            fnv_mix_u8(h, item.mr->cast_shadows ? 1u : 0u);
        }
    }

    fnv_mix_u64(h, physics.compute_state_hash());

    // Deterministically mix active Rank 31 Cloth & Hair XPBD states sorted by persistent ID/name
    struct ClothHairHashEntry {
        bool has_pid = false;
        uint64_t pid_hi = 0ULL;
        uint64_t pid_lo = 0ULL;
        bool has_name = false;
        std::string_view name{};
        uint64_t entity_packed = 0ULL;
        uint8_t kind = 0u; // 0=Cloth, 1=Hair
        uint64_t sim_hash = 0ULL;
    };
    std::vector<ClothHairHashEntry> cloth_hair_hashes;
    auto push_ch = [&](ecs::Entity e, uint8_t kind, uint64_t sh) {
        ClothHairHashEntry ch{};
        ch.entity_packed = e.packed();
        ch.kind = kind;
        ch.sim_hash = sh;
        if (const auto* pid = world.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
            ch.has_pid = true;
            ch.pid_hi = pid->hi;
            ch.pid_lo = pid->lo;
        }
        if (const auto* nc = world.get<ecs::NameComponent>(e); nc && !nc->view().empty()) {
            ch.has_name = true;
            ch.name = nc->view();
            if (!ch.has_pid) {
                const scene::EntityId derived = scene::EntityId::from_path("stratum.save.dynamic", nc->view());
                ch.has_pid = true;
                ch.pid_hi = derived.hi;
                ch.pid_lo = derived.lo;
            }
        }
        cloth_hair_hashes.push_back(ch);
    };
    world.each<ecs::ClothComponent>([&](ecs::Entity e, const ecs::ClothComponent& cl) {
        if (!cl.enabled) return;
        if (const physics::ClothSim* sim = physics::get_cloth_sim(cl); sim && sim->is_initialized()) {
            push_ch(e, 0u, sim->compute_state_hash() ^ 0x434C4F54483155ULL);
        }
    });
    world.each<ecs::HairComponent>([&](ecs::Entity e, const ecs::HairComponent& hr) {
        if (!hr.enabled) return;
        if (const physics::HairSim* sim = physics::get_hair_sim(hr); sim && sim->is_initialized()) {
            push_ch(e, 1u, sim->compute_state_hash() ^ 0x484149523155ULL);
        }
    });
    if (!cloth_hair_hashes.empty()) {
        std::sort(cloth_hair_hashes.begin(), cloth_hair_hashes.end(),
                  [](const ClothHairHashEntry& a, const ClothHairHashEntry& b) noexcept {
                      if (a.has_pid != b.has_pid) return a.has_pid;
                      if (a.has_pid) {
                          if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                          if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                      }
                      if (a.has_name != b.has_name) return a.has_name;
                      if (a.has_name && a.name != b.name) return a.name < b.name;
                      if (a.kind != b.kind) return a.kind < b.kind;
                      return a.entity_packed < b.entity_packed;
                  });
        fnv_mix_u64(h, static_cast<uint64_t>(cloth_hair_hashes.size()));
        for (const ClothHairHashEntry& ch : cloth_hair_hashes) {
            if (ch.has_pid) {
                fnv_mix_u8(h, 2u);
                fnv_mix_u64(h, ch.pid_hi);
                fnv_mix_u64(h, ch.pid_lo);
            } else if (ch.has_name) {
                fnv_mix_u8(h, 1u);
                fnv_mix_u64(h, static_cast<uint64_t>(ch.name.size()));
                fnv_mix_bytes(h, ch.name.data(), ch.name.size());
            } else {
                fnv_mix_u8(h, 0u);
                fnv_mix_u64(h, ch.entity_packed);
            }
            fnv_mix_u8(h, ch.kind);
            fnv_mix_u64(h, ch.sim_hash);
        }
    }
    return h;
}

uint64_t compute_simulation_state_hash(const SimulationStateHashContext& ctx) noexcept {
    uint64_t h = kFnvOffset;
    if (ctx.world != nullptr && ctx.physics != nullptr) {
        h = compute_simulation_state_hash(*ctx.world, *ctx.physics);
    } else if (ctx.world != nullptr) {
        const physics::PhysicsWorld empty_physics{};
        h = compute_simulation_state_hash(*ctx.world, empty_physics);
    } else if (ctx.physics != nullptr) {
        fnv_mix_u64(h, ctx.physics->compute_state_hash());
    }

    if (ctx.particles != nullptr) {
        fnv_mix_u64(h, kSubsystemTagParticles);
        fnv_mix_u64(h, ctx.particles->compute_state_hash(ctx.world));
    }
    if (ctx.ai != nullptr) {
        fnv_mix_u64(h, kSubsystemTagAi);
        fnv_mix_u64(h, ctx.ai->compute_state_hash(ctx.world));
    }
    if (ctx.scripts != nullptr) {
        fnv_mix_u64(h, kSubsystemTagScripts);
        fnv_mix_u64(h, ctx.scripts->compute_state_hash(ctx.world));
    }
    if (ctx.anim != nullptr && ctx.anim_hash_fn != nullptr) {
        fnv_mix_u64(h, kSubsystemTagAnim);
        fnv_mix_u64(h, ctx.anim_hash_fn(ctx.anim, ctx.world));
    }
    if (ctx.sequence_player != nullptr) {
        fnv_mix_u64(h, kSubsystemTagSequence);
        fnv_mix_u64(h, ctx.sequence_player->compute_state_hash());
    }
    if (ctx.crowd != nullptr) {
        fnv_mix_u64(h, kSubsystemTagCrowd);
        fnv_mix_u64(h, ctx.crowd->compute_state_hash(ctx.world));
    }
    if (ctx.audio != nullptr) {
        fnv_mix_u64(h, kSubsystemTagAudio);
        fnv_mix_u64(h, ctx.audio->compute_state_hash(ctx.world));
    }
    if (ctx.ui != nullptr && ctx.ui->is_initialized()) {
        try {
            fnv_mix_u64(h, kSubsystemTagUi);
            fnv_mix_u64(h, ctx.ui->compute_state_hash());
        } catch (...) {
        }
    }
    if (ctx.world_streamer != nullptr && ctx.world_streamer->is_initialized()) {
        try {
            fnv_mix_u64(h, kSubsystemTagWorldStreamer);
            fnv_mix_u64(h, ctx.world_streamer->compute_state_hash());
        } catch (...) {
        }
    }
    if (ctx.clock != nullptr) {
        fnv_mix_u64(h, kSubsystemTagClock);
        fnv_mix_u64(h, ctx.clock->compute_state_hash());
    }
    if (ctx.input_buffer != nullptr) {
        fnv_mix_u64(h, kSubsystemTagInputBuffer);
        fnv_mix_u64(h, ctx.input_buffer->compute_state_hash());
    }
    if (ctx.plugins != nullptr) {
        fnv_mix_u64(h, kSubsystemTagPlugins);
        fnv_mix_u64(h, ctx.plugins->compute_plugins_state_hash());
    }
    if (ctx.controller_vy != nullptr && !ctx.controller_vy->empty()) {
        try {
            std::vector<std::pair<std::string_view, float>> vy_sorted;
            vy_sorted.reserve(ctx.controller_vy->size());
            for (const auto& [k, v] : *ctx.controller_vy) {
                vy_sorted.emplace_back(k, v);
            }
            std::sort(vy_sorted.begin(), vy_sorted.end(),
                      [](const auto& a, const auto& b) noexcept { return a.first < b.first; });
            fnv_mix_u64(h, kSubsystemTagControllerVy);
            fnv_mix_u64(h, static_cast<uint64_t>(vy_sorted.size()));
            for (const auto& [k, v] : vy_sorted) {
                fnv_mix_u64(h, static_cast<uint64_t>(k.size()));
                fnv_mix_bytes(h, k.data(), k.size());
                fnv_mix_f32(h, v);
            }
        } catch (...) {
        }
    }
    if (ctx.prefab_spawn_seq.has_value()) {
        fnv_mix_u64(h, kSubsystemTagPrefabSeq);
        fnv_mix_u64(h, *ctx.prefab_spawn_seq);
    }
    if (ctx.world_origin != nullptr && !ctx.world_origin->is_default_origin()) {
        constexpr uint64_t kSubsystemTagWorldOrigin = 0x574F524C444F5247ULL; // "WORLDORG"
        fnv_mix_u64(h, kSubsystemTagWorldOrigin);
        auto mix_f64 = [&](double d) noexcept {
            if (std::isnan(d)) {
                fnv_mix_u64(h, 0x7FF8000000000000ULL);
                return;
            }
            if (d == 0.0) d = 0.0;
            fnv_mix_u64(h, std::bit_cast<uint64_t>(d));
        };
        mix_f64(ctx.world_origin->origin_world_m.x);
        mix_f64(ctx.world_origin->origin_world_m.y);
        mix_f64(ctx.world_origin->origin_world_m.z);
        fnv_mix_u64(h, static_cast<uint64_t>(ctx.world_origin->sector_x));
        fnv_mix_u64(h, static_cast<uint64_t>(ctx.world_origin->sector_y));
        fnv_mix_u64(h, static_cast<uint64_t>(ctx.world_origin->sector_z));
        fnv_mix_u64(h, ctx.world_origin->rebase_count);
    }
    if (ctx.destruction != nullptr && !ctx.destruction->empty()) {
        constexpr uint64_t kSubsystemTagDestruction = 0x4445535452554354ULL; // "DESTRUCT"
        fnv_mix_u64(h, kSubsystemTagDestruction);
        fnv_mix_u64(h, ctx.destruction->compute_state_hash(ctx.world));
    }
    if (ctx.env_interaction != nullptr && !ctx.env_interaction->empty()) {
        constexpr uint64_t kSubsystemTagEnvInteraction = 0x454E56494E544552ULL; // "ENVINTER"
        fnv_mix_u64(h, kSubsystemTagEnvInteraction);
        fnv_mix_u64(h, ctx.env_interaction->compute_state_hash());
    }
    return h;
}

ReplayTickInput capture_tick_input(uint64_t tick,
                                   const FixedStepInputBuffer& input_buffer,
                                   std::span<const SimulationEntityDrive> entity_drives) {
    ReplayTickInput out{};
    out.tick = tick;

    static_assert(FixedStepInputBuffer::kActionCount <= 32u);
    for (size_t i = 0; i < FixedStepInputBuffer::kActionCount; ++i) {
        const auto act = static_cast<platform::ActionId>(i);
        const uint32_t bit = 1u << static_cast<uint32_t>(i);
        if (input_buffer.is_pressed(act)) {
            out.action_bits |= bit;
        }
        if (input_buffer.just_pressed(act)) {
            out.pressed_bits |= bit;
        }
        if (input_buffer.just_released(act)) {
            out.released_bits |= bit;
        }
    }

    for (size_t i = 0; i < FixedStepInputBuffer::kAxisCount; ++i) {
        out.axes[i] = input_buffer.axis(static_cast<platform::AxisId>(i));
    }
    out.mouse_pos = input_buffer.mouse_position();

    static_assert(FixedStepInputBuffer::kMouseButtonCount <= 8u);
    for (uint8_t b = 0; b < FixedStepInputBuffer::kMouseButtonCount; ++b) {
        const uint8_t bit = static_cast<uint8_t>(1u << b);
        if (input_buffer.is_mouse_button_pressed(b)) {
            out.mouse_buttons |= bit;
        }
        if (input_buffer.just_mouse_button_pressed(b)) {
            out.mouse_pressed |= bit;
        }
        if (input_buffer.just_mouse_button_released(b)) {
            out.mouse_released |= bit;
        }
    }

    for (size_t sc = 0u; sc < FixedStepInputBuffer::kMaxScancodes; ++sc) {
        const int code = static_cast<int>(sc);
        if (input_buffer.is_key_pressed(code)) {
            out.keys_held.push_back(static_cast<uint16_t>(sc));
        }
        if (input_buffer.just_key_pressed(code)) {
            out.keys_pressed.push_back(static_cast<uint16_t>(sc));
        }
        if (input_buffer.just_key_released(code)) {
            out.keys_released.push_back(static_cast<uint16_t>(sc));
        }
    }
    out.key_mods = input_buffer.key_mods();
    out.text_input = std::string(input_buffer.text_input());
    if (!entity_drives.empty()) {
        out.entity_drives.assign(entity_drives.begin(), entity_drives.end());
        std::sort(out.entity_drives.begin(), out.entity_drives.end(),
                  [](const SimulationEntityDrive& a, const SimulationEntityDrive& b) noexcept {
                      return a.entity < b.entity;
                  });
    }

    return out;
}

void apply_tick_input(const ReplayTickInput& input,
                      FixedStepInputBuffer& input_buffer,
                      float fixed_dt,
                      std::vector<SimulationEntityDrive>* out_drives) {
    std::array<bool, FixedStepInputBuffer::kActionCount> held_actions{};
    std::array<bool, FixedStepInputBuffer::kActionCount> just_pressed{};
    std::array<bool, FixedStepInputBuffer::kActionCount> just_released{};
    for (size_t i = 0; i < FixedStepInputBuffer::kActionCount; ++i) {
        const uint32_t bit = 1u << static_cast<uint32_t>(i);
        held_actions[i] = (input.action_bits & bit) != 0u;
        just_pressed[i] = (input.pressed_bits & bit) != 0u;
        just_released[i] = (input.released_bits & bit) != 0u;
    }

    std::array<bool, FixedStepInputBuffer::kMouseButtonCount> held_mouse{};
    std::array<bool, FixedStepInputBuffer::kMouseButtonCount> mouse_pressed{};
    std::array<bool, FixedStepInputBuffer::kMouseButtonCount> mouse_released{};
    for (uint8_t b = 0; b < FixedStepInputBuffer::kMouseButtonCount; ++b) {
        const uint8_t bit = static_cast<uint8_t>(1u << b);
        held_mouse[b] = (input.mouse_buttons & bit) != 0u;
        mouse_pressed[b] = (input.mouse_pressed & bit) != 0u;
        mouse_released[b] = (input.mouse_released & bit) != 0u;
    }

    input_buffer.override_fixed_step_input(
        held_actions,
        just_pressed,
        just_released,
        input.axes,
        input.mouse_pos,
        held_mouse,
        mouse_pressed,
        mouse_released,
        fixed_dt,
        input.keys_held,
        input.keys_pressed,
        input.keys_released,
        input.key_mods,
        input.text_input);

    if (out_drives != nullptr) {
        *out_drives = input.entity_drives;
    }
}

Result<std::vector<uint8_t>> serialize_replay_bytes(const ReplayData& data) {
    if (!std::isfinite(data.header.fixed_dt) ||
        data.header.fixed_dt < SimulationClock::kMinFixedDt ||
        data.header.fixed_dt > SimulationClock::kMaxFixedDt) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid replay fixed_dt"));
    }
    if (data.ticks.size() > kMaxReplayRecords || data.checkpoints.size() > kMaxReplayRecords) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Replay exceeds record limit"));
    }

    const size_t approx_bytes =
        kHeaderBytes +
        data.ticks.size() * (kTickRecordBytes + 16u) +
        data.checkpoints.size() * kCheckpointBytes;
    std::vector<uint8_t> buf;
    buf.reserve(approx_bytes);

    buf.insert(buf.end(), std::begin(kReplayMagic), std::end(kReplayMagic));
    write_u32_le(buf, kReplayFormatVersion);
    write_u64_le(buf, data.header.seed);
    write_f64_le(buf, data.header.fixed_dt);
    write_u64_le(buf, data.header.scene_hash);
    write_u32_le(buf, static_cast<uint32_t>(data.ticks.size()));
    write_u32_le(buf, data.header.checkpoint_interval);
    write_u32_le(buf, static_cast<uint32_t>(data.checkpoints.size()));

    auto write_u16_list = [&](const std::vector<uint16_t>& v) -> Status {
        if (v.size() > kMaxReplayKeysPerTick) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Replay key list exceeds limit"));
        }
        write_u16_le(buf, static_cast<uint16_t>(v.size()));
        for (uint16_t k : v) {
            write_u16_le(buf, k);
        }
        return {};
    };

    for (const ReplayTickInput& t : data.ticks) {
        write_u64_le(buf, t.tick);
        write_u32_le(buf, t.action_bits);
        write_u32_le(buf, t.pressed_bits);
        write_u32_le(buf, t.released_bits);
        for (float a : t.axes) {
            write_f32_le(buf, a);
        }
        write_f32_le(buf, t.mouse_pos.x);
        write_f32_le(buf, t.mouse_pos.y);
        write_u8(buf, t.mouse_buttons);
        write_u8(buf, t.mouse_pressed);
        write_u8(buf, t.mouse_released);

        if (auto st = write_u16_list(t.keys_held); !st) return std::unexpected(st.error());
        if (auto st = write_u16_list(t.keys_pressed); !st) return std::unexpected(st.error());
        if (auto st = write_u16_list(t.keys_released); !st) return std::unexpected(st.error());
        write_u8(buf, t.key_mods);
        if (t.text_input.size() > kMaxReplayTextBytes) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Replay text_input exceeds limit"));
        }
        write_u32_le(buf, static_cast<uint32_t>(t.text_input.size()));
        if (!t.text_input.empty()) {
            const auto* p = reinterpret_cast<const uint8_t*>(t.text_input.data());
            buf.insert(buf.end(), p, p + t.text_input.size());
        }
        if (t.entity_drives.size() > kMaxReplayDrivesPerTick) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Replay entity_drives exceeds limit"));
        }
        write_u16_le(buf, static_cast<uint16_t>(t.entity_drives.size()));
        for (const SimulationEntityDrive& d : t.entity_drives) {
            if (d.entity.size() > kMaxReplayDriveNameBytes) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Replay drive entity name too long"));
            }
            write_u32_le(buf, static_cast<uint32_t>(d.entity.size()));
            if (!d.entity.empty()) {
                const auto* p = reinterpret_cast<const uint8_t*>(d.entity.data());
                buf.insert(buf.end(), p, p + d.entity.size());
            }
            uint8_t flags = 0u;
            if (d.has_move_vel) flags |= 1u << 0;
            if (d.has_force)    flags |= 1u << 1;
            if (d.has_impulse)  flags |= 1u << 2;
            write_u8(buf, flags);
            if (d.has_move_vel) {
                write_f32_le(buf, d.move_vel.x);
                write_f32_le(buf, d.move_vel.y);
                write_f32_le(buf, d.move_vel.z);
            }
            if (d.has_force) {
                write_f32_le(buf, d.force.x);
                write_f32_le(buf, d.force.y);
                write_f32_le(buf, d.force.z);
            }
            if (d.has_impulse) {
                write_f32_le(buf, d.impulse.x);
                write_f32_le(buf, d.impulse.y);
                write_f32_le(buf, d.impulse.z);
            }
        }
    }

    for (const ReplayCheckpoint& cp : data.checkpoints) {
        write_u64_le(buf, cp.tick);
        write_u64_le(buf, cp.state_hash);
    }
    return buf;
}

Status save_replay(const std::filesystem::path& path, const ReplayData& data) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Replay path is empty"));
    }
    auto bytes_res = serialize_replay_bytes(data);
    if (!bytes_res) {
        return std::unexpected(bytes_res.error());
    }
    const std::vector<uint8_t>& buf = *bytes_res;

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create directory for replay '" + path.string() + "': " + ec.message()));
        }
    }

    std::filesystem::path tmp_path = path;
    tmp_path += "." + std::to_string(core::os_pid()) + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed to open replay file for writing: " + tmp_path.string()));
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed writing replay file: " + tmp_path.string()));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp_path, path); !st) {
        std::filesystem::remove(tmp_path, ec);
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to commit replay file '" + path.string() + "': " + st.error().message));
    }
    return {};
}

Result<ReplayData> load_replay(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Replay file not found: " + path.string()));
    }
    const std::streamoff end_pos = ifs.tellg();
    if (end_pos < static_cast<std::streamoff>(kHeaderBytes)) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Replay file too small: " + path.string()));
    }
    std::vector<uint8_t> raw(static_cast<size_t>(end_pos));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(raw.data()), end_pos);
    if (static_cast<size_t>(ifs.gcount()) != raw.size()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed reading replay file: " + path.string()));
    }

    ByteReader r{raw.data(), raw.size(), 0};
    ReplayData out{};

    if (!r.read_bytes(out.header.magic, 4u) ||
        std::memcmp(out.header.magic, kReplayMagic, 4u) != 0) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Invalid replay magic header: " + path.string()));
    }
    if (!r.read_u32_le(out.header.version) ||
        out.header.version < kMinReplayFormatVersion ||
        out.header.version > kReplayFormatVersion) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Unsupported replay version in: " + path.string()));
    }
    if (!r.read_u64_le(out.header.seed) ||
        !r.read_f64_le(out.header.fixed_dt) ||
        !r.read_u64_le(out.header.scene_hash) ||
        !r.read_u32_le(out.header.tick_count) ||
        !r.read_u32_le(out.header.checkpoint_interval) ||
        !r.read_u32_le(out.header.checkpoint_count)) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Truncated replay header: " + path.string()));
    }

    if (!std::isfinite(out.header.fixed_dt) ||
        out.header.fixed_dt < SimulationClock::kMinFixedDt ||
        out.header.fixed_dt > SimulationClock::kMaxFixedDt) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Invalid fixed_dt in replay header"));
    }
    if (out.header.tick_count > kMaxReplayRecords ||
        out.header.checkpoint_count > kMaxReplayRecords) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Replay record count exceeds maximum allowed"));
    }

    if (out.header.version == 1u) {
        const uint64_t expected_size =
            static_cast<uint64_t>(kHeaderBytes) +
            static_cast<uint64_t>(out.header.tick_count) * kTickRecordBytes +
            static_cast<uint64_t>(out.header.checkpoint_count) * kCheckpointBytes;
        if (expected_size != static_cast<uint64_t>(raw.size())) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Replay file size mismatch (truncated or trailing data)"));
        }
    } else {
        const uint64_t min_size =
            static_cast<uint64_t>(kHeaderBytes) +
            static_cast<uint64_t>(out.header.tick_count) * (kTickRecordBytes + 13u) +
            static_cast<uint64_t>(out.header.checkpoint_count) * kCheckpointBytes;
        if (min_size > static_cast<uint64_t>(raw.size())) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Replay v2 file truncated below minimum record bytes"));
        }
    }

    auto read_u16_list = [&](std::vector<uint16_t>& dst) -> bool {
        uint16_t cnt = 0u;
        if (!r.read_u16_le(cnt) || cnt > kMaxReplayKeysPerTick ||
            static_cast<size_t>(cnt) * 2u > (r.size - r.pos)) {
            return false;
        }
        dst.resize(cnt);
        for (uint16_t i = 0u; i < cnt; ++i) {
            if (!r.read_u16_le(dst[i])) return false;
        }
        return true;
    };

    out.ticks.reserve(out.header.tick_count);
    uint64_t prev_tick = 0;
    for (uint32_t i = 0; i < out.header.tick_count; ++i) {
        ReplayTickInput t{};
        if (!r.read_u64_le(t.tick) ||
            !r.read_u32_le(t.action_bits) ||
            !r.read_u32_le(t.pressed_bits) ||
            !r.read_u32_le(t.released_bits)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated replay tick"));
        }
        for (float& a : t.axes) {
            if (!r.read_f32_le(a) || !std::isfinite(a)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Truncated or non-finite replay axis"));
            }
        }
        if (!r.read_f32_le(t.mouse_pos.x) || !std::isfinite(t.mouse_pos.x) ||
            !r.read_f32_le(t.mouse_pos.y) || !std::isfinite(t.mouse_pos.y) ||
            !r.read_u8(t.mouse_buttons) ||
            !r.read_u8(t.mouse_pressed) ||
            !r.read_u8(t.mouse_released)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated replay mouse state"));
        }
        if (out.header.version >= 2u) {
            uint32_t text_len = 0u;
            uint16_t drive_cnt = 0u;
            if (!read_u16_list(t.keys_held) ||
                !read_u16_list(t.keys_pressed) ||
                !read_u16_list(t.keys_released) ||
                !r.read_u8(t.key_mods) ||
                !r.read_u32_le(text_len) || text_len > kMaxReplayTextBytes ||
                text_len > (r.size - r.pos)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt replay v2 key/text section"));
            }
            if (text_len > 0u) {
                t.text_input.resize(text_len);
                if (!r.read_bytes(t.text_input.data(), text_len)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated replay v2 text_input"));
                }
            }
            if (!r.read_u16_le(drive_cnt) || drive_cnt > kMaxReplayDrivesPerTick) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt replay v2 entity_drives count"));
            }
            t.entity_drives.reserve(drive_cnt);
            for (uint16_t di = 0u; di < drive_cnt; ++di) {
                SimulationEntityDrive d{};
                uint32_t name_len = 0u;
                uint8_t flags = 0u;
                if (!r.read_u32_le(name_len) || name_len > kMaxReplayDriveNameBytes ||
                    name_len > (r.size - r.pos)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt replay v2 drive entity name"));
                }
                if (name_len > 0u) {
                    d.entity.resize(name_len);
                    if (!r.read_bytes(d.entity.data(), name_len)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated replay v2 drive entity name"));
                    }
                }
                if (!r.read_u8(flags) || (flags & ~0x07u) != 0u) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt replay v2 drive flags"));
                }
                d.has_move_vel = (flags & (1u << 0)) != 0u;
                d.has_force    = (flags & (1u << 1)) != 0u;
                d.has_impulse  = (flags & (1u << 2)) != 0u;
                auto read_f3_finite = [&](Float3& v) -> bool {
                    return r.read_f32_le(v.x) && r.read_f32_le(v.y) && r.read_f32_le(v.z) &&
                           std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
                };
                if ((d.has_move_vel && !read_f3_finite(d.move_vel)) ||
                    (d.has_force && !read_f3_finite(d.force)) ||
                    (d.has_impulse && !read_f3_finite(d.impulse))) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt replay v2 drive vector"));
                }
                t.entity_drives.push_back(std::move(d));
            }
        }
        if (i > 0 && t.tick <= prev_tick) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Non-monotonic tick in replay"));
        }
        prev_tick = t.tick;
        out.ticks.push_back(std::move(t));
    }

    out.checkpoints.reserve(out.header.checkpoint_count);
    uint64_t prev_cp_tick = 0;
    for (uint32_t i = 0; i < out.header.checkpoint_count; ++i) {
        ReplayCheckpoint cp{};
        if (!r.read_u64_le(cp.tick) || !r.read_u64_le(cp.state_hash)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated replay checkpoint"));
        }
        if (i > 0 && cp.tick <= prev_cp_tick) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Non-monotonic checkpoint tick"));
        }
        prev_cp_tick = cp.tick;
        out.checkpoints.push_back(cp);
    }

    if (r.pos != raw.size()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Replay file size mismatch (trailing unread bytes)"));
    }

    return out;
}

void ReplayRecorder::begin(uint64_t seed,
                           double fixed_dt,
                           uint64_t scene_hash,
                           uint32_t checkpoint_interval) {
    data_ = ReplayData{};
    std::memcpy(data_.header.magic, kReplayMagic, 4u);
    data_.header.version = kReplayFormatVersion;
    data_.header.seed = seed;
    data_.header.fixed_dt = fixed_dt;
    data_.header.scene_hash = scene_hash;
    data_.header.tick_count = 0;
    data_.header.checkpoint_interval = checkpoint_interval;
    data_.header.checkpoint_count = 0;
    recording_ = true;
}

void ReplayRecorder::record_tick_input(uint64_t tick,
                                       const FixedStepInputBuffer& input_buffer,
                                       std::span<const SimulationEntityDrive> entity_drives) {
    if (!recording_) {
        return;
    }
    record_tick_input(capture_tick_input(tick, input_buffer, entity_drives));
}

void ReplayRecorder::record_tick_input(const ReplayTickInput& input) {
    if (!recording_) {
        return;
    }
    data_.ticks.push_back(input);
    data_.header.tick_count = static_cast<uint32_t>(data_.ticks.size());
}

void ReplayRecorder::record_checkpoint_if_due(uint64_t tick,
                                              const ecs::World& world,
                                              const physics::PhysicsWorld& physics) {
    SimulationStateHashContext ctx{};
    ctx.world = &world;
    ctx.physics = &physics;
    record_checkpoint_if_due(tick, ctx);
}

void ReplayRecorder::record_checkpoint_if_due(uint64_t tick,
                                              const SimulationStateHashContext& ctx) {
    if (!recording_ || data_.header.checkpoint_interval == 0u) {
        return;
    }
    if ((tick % data_.header.checkpoint_interval) != 0u) {
        return;
    }
    const uint64_t h = compute_simulation_state_hash(ctx);
    data_.checkpoints.push_back(ReplayCheckpoint{tick, h});
    data_.header.checkpoint_count = static_cast<uint32_t>(data_.checkpoints.size());
}

void ReplayRecorder::finish() noexcept {
    recording_ = false;
    data_.header.tick_count = static_cast<uint32_t>(data_.ticks.size());
    data_.header.checkpoint_count = static_cast<uint32_t>(data_.checkpoints.size());
}

void ReplayRecorder::clear() noexcept {
    data_ = ReplayData{};
    recording_ = false;
}

Status ReplayRecorder::save(const std::filesystem::path& path) const {
    return save_replay(path, data_);
}

Status ReplayPlayer::load(const std::filesystem::path& path) {
    auto res = load_replay(path);
    if (!res) {
        return std::unexpected(res.error());
    }
    set_replay(std::move(*res));
    return {};
}

void ReplayPlayer::set_replay(ReplayData data) {
    data_ = std::move(data);
    data_.header.tick_count = static_cast<uint32_t>(data_.ticks.size());
    data_.header.checkpoint_count = static_cast<uint32_t>(data_.checkpoints.size());
    loaded_ = true;
    reset();
}

void ReplayPlayer::reset() noexcept {
    tick_cursor_ = 0;
    checkpoint_cursor_ = 0;
    skipped_checkpoints_ = 0u;
    verify_ = ReplayVerifyResult{};
    resumed_ = false;
    if (loaded_) {
        verify_.expected_checkpoints = static_cast<uint32_t>(data_.checkpoints.size());
        verify_.expected_total_ticks = static_cast<uint64_t>(data_.ticks.size());
    }
}

void ReplayPlayer::clear() noexcept {
    data_ = ReplayData{};
    tick_cursor_ = 0;
    checkpoint_cursor_ = 0;
    skipped_checkpoints_ = 0u;
    verify_ = ReplayVerifyResult{};
    loaded_ = false;
    resumed_ = false;
}

Status ReplayPlayer::validate_header(uint64_t scene_hash,
                                     double fixed_dt,
                                     uint64_t seed,
                                     double fixed_dt_epsilon) {
    verify_.verified = false;
    if (!loaded_) {
        verify_.matched = false;
        verify_.mismatch_reason = "No replay loaded for header validation";
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    verify_.header_validated = true;
    verify_.scene_hash_matched = (data_.header.scene_hash == scene_hash);
    verify_.fixed_dt_matched =
        std::isfinite(fixed_dt) &&
        std::isfinite(data_.header.fixed_dt) &&
        (std::abs(data_.header.fixed_dt - fixed_dt) <= fixed_dt_epsilon);
    verify_.seed_matched = (data_.header.seed == seed);

    if (verify_.scene_hash_matched && verify_.fixed_dt_matched && verify_.seed_matched) {
        return {};
    }

    std::string reason;
    auto append_reason = [&](const std::string& part) {
        if (!reason.empty()) {
            reason += "; ";
        }
        reason += part;
    };
    if (!verify_.scene_hash_matched) {
        append_reason(
            "Replay header scene_hash mismatch (replay=0x" + format_hex_u64(data_.header.scene_hash) +
            ", session=0x" + format_hex_u64(scene_hash) + ")");
    }
    if (!verify_.fixed_dt_matched) {
        append_reason(
            "Replay header fixed_dt mismatch (replay=" + format_f64_precise(data_.header.fixed_dt) +
            ", session=" + format_f64_precise(fixed_dt) + ")");
    }
    if (!verify_.seed_matched) {
        append_reason(
            "Replay header seed mismatch (replay=0x" + format_hex_u64(data_.header.seed) +
            ", session=0x" + format_hex_u64(seed) + ")");
    }

    verify_.matched = false;
    verify_.mismatch_reason = reason;
    return std::unexpected(make_error(ErrorCode::ValidationError, std::move(reason)));
}

Status ReplayPlayer::seek_for_resumed_session(uint64_t resumed_tick, uint64_t current_state_hash) {
    verify_.verified = false;
    if (!loaded_) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "No replay loaded for resumed session seek"));
    }
    if (resumed_tick == 0ULL) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "resumed_tick must be > 0"));
    }

    const ReplayCheckpoint* resume_cp = nullptr;
    for (const ReplayCheckpoint& cp : data_.checkpoints) {
        if (cp.tick == resumed_tick) {
            resume_cp = &cp;
            break;
        }
    }
    if (resume_cp == nullptr) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Cannot resume replay at tick " + std::to_string(resumed_tick) +
                ": no recorded checkpoint exists at that tick"));
    }
    if (resume_cp->state_hash != current_state_hash) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Cannot resume replay at tick " + std::to_string(resumed_tick) +
                ": state hash mismatch (expected=0x" + format_hex_u64(resume_cp->state_hash) +
                ", actual=0x" + format_hex_u64(current_state_hash) + ")"));
    }

    tick_cursor_ = 0u;
    while (tick_cursor_ < data_.ticks.size() && data_.ticks[tick_cursor_].tick <= resumed_tick) {
        ++tick_cursor_;
    }
    checkpoint_cursor_ = 0u;
    while (checkpoint_cursor_ < data_.checkpoints.size() &&
           data_.checkpoints[checkpoint_cursor_].tick <= resumed_tick) {
        ++checkpoint_cursor_;
    }

    const bool keep_header_validated = verify_.header_validated;
    const bool keep_scene_matched = verify_.scene_hash_matched;
    const bool keep_dt_matched = verify_.fixed_dt_matched;
    const bool keep_seed_matched = verify_.seed_matched;

    skipped_checkpoints_ = 0u;
    verify_ = ReplayVerifyResult{};
    verify_.header_validated = keep_header_validated;
    verify_.scene_hash_matched = keep_scene_matched;
    verify_.fixed_dt_matched = keep_dt_matched;
    verify_.seed_matched = keep_seed_matched;
    verify_.expected_checkpoints =
        static_cast<uint32_t>(data_.checkpoints.size() - checkpoint_cursor_);
    verify_.expected_total_ticks =
        static_cast<uint64_t>(data_.ticks.size() - tick_cursor_);
    resumed_ = true;
    return {};
}

bool ReplayPlayer::apply_tick_input(
    uint64_t tick,
    FixedStepInputBuffer& input_buffer,
    std::vector<SimulationEntityDrive>* out_drives) noexcept {
    if (!loaded_) {
        input_buffer.clear();
        if (out_drives != nullptr) out_drives->clear();
        verify_.verified = false;
        verify_.matched = false;
        if (verify_.first_diverging_tick == 0ULL) {
            verify_.first_diverging_tick = tick;
        }
        try {
            if (verify_.mismatch_reason.empty()) {
                verify_.mismatch_reason = "No replay loaded when applying tick " + std::to_string(tick);
            }
        } catch (...) {
        }
        return false;
    }
    while (tick_cursor_ < data_.ticks.size() && data_.ticks[tick_cursor_].tick < tick) {
        ++tick_cursor_;
    }
    if (tick_cursor_ < data_.ticks.size() && data_.ticks[tick_cursor_].tick == tick) {
        try {
            stratum::runtime::apply_tick_input(
                data_.ticks[tick_cursor_],
                input_buffer,
                static_cast<float>(data_.header.fixed_dt),
                out_drives);
        } catch (...) {
            input_buffer.clear();
            if (out_drives != nullptr) out_drives->clear();
            verify_.verified = false;
            verify_.matched = false;
            return false;
        }
        ++tick_cursor_;
        ++verify_.ticks_replayed;
        verify_.completed_all_ticks =
            (tick_cursor_ >= data_.ticks.size()) &&
            (verify_.ticks_replayed == verify_.expected_total_ticks);
        return true;
    }
    // Fail fast on missing tick: NEVER leave stale held inputs or entity drives active!
    input_buffer.clear();
    if (out_drives != nullptr) {
        out_drives->clear();
    }
    verify_.verified = false;
    if (verify_.matched) {
        verify_.matched = false;
        verify_.first_diverging_tick = tick;
        try {
            verify_.mismatch_reason =
                "Missing replay tick input at tick " + std::to_string(tick);
        } catch (...) {
        }
    }
    return false;
}

bool ReplayPlayer::verify_checkpoint_if_present(uint64_t tick,
                                                const ecs::World& world,
                                                const physics::PhysicsWorld& physics) noexcept {
    SimulationStateHashContext ctx{};
    ctx.world = &world;
    ctx.physics = &physics;
    return verify_checkpoint_if_present(tick, ctx);
}

bool ReplayPlayer::verify_checkpoint_if_present(uint64_t tick,
                                                const SimulationStateHashContext& ctx) noexcept {
    verify_.verified = false;
    if (!loaded_) {
        verify_.matched = false;
        try {
            if (verify_.mismatch_reason.empty()) {
                verify_.mismatch_reason = "No replay loaded during checkpoint verification";
            }
        } catch (...) {
        }
        return false;
    }

    // Strict no-skip-ahead: ANY checkpoint strictly before `tick` was skipped -> fail immediately!
    bool skipped_any = false;
    while (checkpoint_cursor_ < data_.checkpoints.size() &&
           data_.checkpoints[checkpoint_cursor_].tick < tick) {
        const uint64_t missed_tick = data_.checkpoints[checkpoint_cursor_].tick;
        ++checkpoint_cursor_;
        ++skipped_checkpoints_;
        verify_.missing_checkpoints = skipped_checkpoints_;
        if (verify_.first_missing_tick == 0ULL) {
            verify_.first_missing_tick = missed_tick;
        }
        if (verify_.matched) {
            verify_.matched = false;
            verify_.first_diverging_tick = missed_tick;
            try {
                verify_.mismatch_reason =
                    "Skipped replay checkpoint at tick " + std::to_string(missed_tick) +
                    " (advanced directly to tick " + std::to_string(tick) + ")";
            } catch (...) {
            }
        }
        skipped_any = true;
    }

    if (checkpoint_cursor_ >= data_.checkpoints.size() ||
        data_.checkpoints[checkpoint_cursor_].tick != tick) {
        return !skipped_any;
    }

    const ReplayCheckpoint& cp = data_.checkpoints[checkpoint_cursor_++];
    const uint64_t actual = compute_simulation_state_hash(ctx);
    ++verify_.checkpoints_checked;
    if (actual != cp.state_hash) {
        if (verify_.matched) {
            verify_.matched = false;
            verify_.first_diverging_tick = tick;
            verify_.expected_hash = cp.state_hash;
            verify_.actual_hash = actual;
            try {
                verify_.mismatch_reason =
                    "Replay state hash mismatch at tick " + std::to_string(tick) +
                    " (expected=0x" + format_hex_u64(cp.state_hash) +
                    ", actual=0x" + format_hex_u64(actual) + ")";
            } catch (...) {
            }
        }
        return false;
    }
    return !skipped_any;
}

Status ReplayPlayer::finalize_verification(bool allow_empty_checkpoints) {
    verify_.verified = false;
    if (!loaded_) {
        verify_.matched = false;
        verify_.mismatch_reason = "Replay verification failed: no replay loaded";
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    const uint32_t remaining_checkpoints =
        (checkpoint_cursor_ < data_.checkpoints.size())
            ? static_cast<uint32_t>(data_.checkpoints.size() - checkpoint_cursor_)
            : 0u;
    verify_.missing_checkpoints = skipped_checkpoints_ + remaining_checkpoints;
    if (remaining_checkpoints > 0u && verify_.first_missing_tick == 0ULL) {
        verify_.first_missing_tick = data_.checkpoints[checkpoint_cursor_].tick;
    }
    verify_.completed_all_ticks =
        (tick_cursor_ >= data_.ticks.size()) &&
        (verify_.ticks_replayed == verify_.expected_total_ticks);

    if (!verify_.header_validated) {
        verify_.matched = false;
        verify_.mismatch_reason =
            "Replay header was not validated (scene_hash, fixed_dt, seed unchecked)";
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    if (!verify_.scene_hash_matched || !verify_.fixed_dt_matched || !verify_.seed_matched) {
        verify_.matched = false;
        if (verify_.mismatch_reason.empty()) {
            verify_.mismatch_reason = "Replay header validation failed";
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    if (!allow_empty_checkpoints && verify_.expected_checkpoints == 0u) {
        verify_.matched = false;
        verify_.mismatch_reason =
            "Replay contains 0 checkpoints (empty checkpoint list rejected)";
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    if (!verify_.matched) {
        if (verify_.mismatch_reason.empty()) {
            verify_.mismatch_reason =
                "Replay state diverged at tick " + std::to_string(verify_.first_diverging_tick);
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    if (verify_.missing_checkpoints > 0u ||
        verify_.checkpoints_checked != verify_.expected_checkpoints) {
        verify_.matched = false;
        verify_.mismatch_reason =
            "Incomplete replay checkpoint verification: checked " +
            std::to_string(verify_.checkpoints_checked) + "/" +
            std::to_string(verify_.expected_checkpoints) + " checkpoints (" +
            std::to_string(verify_.missing_checkpoints) + " missing, first_missing_tick=" +
            std::to_string(verify_.first_missing_tick) + ")";
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    if (!is_finished() || !verify_.completed_all_ticks) {
        verify_.matched = false;
        verify_.mismatch_reason =
            "Incomplete replay playback: replayed " +
            std::to_string(verify_.ticks_replayed) + "/" +
            std::to_string(verify_.expected_total_ticks) + " ticks (finished=" +
            (is_finished() ? "true" : "false") + ")";
        return std::unexpected(make_error(ErrorCode::ValidationError, verify_.mismatch_reason));
    }

    verify_.verified = true;
    verify_.mismatch_reason.clear();
    return {};
}

} // namespace stratum::runtime
