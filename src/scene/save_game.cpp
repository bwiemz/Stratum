#include "stratum/scene/save_game.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace stratum::scene {

namespace {

// Scene-tagged tracked allocator so serialization / file I/O scratch buffers are tracked
// under MemoryTag::Scene and reach 0 live bytes immediately on scope exit.
template <typename T>
class SceneAllocator {
public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::true_type;

    constexpr SceneAllocator() noexcept = default;

    template <typename U>
    constexpr SceneAllocator(const SceneAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        size_t bytes = 0;
        if (!core::checked_mul(n, sizeof(T), bytes)) {
            throw std::bad_alloc();
        }
        const size_t align = std::max<size_t>(alignof(T), 16u);
        return static_cast<T*>(tracked_alloc(bytes, align, MemoryTag::Scene));
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_free(p, n * sizeof(T), MemoryTag::Scene);
    }

    template <typename U>
    constexpr bool operator==(const SceneAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using SceneVector = std::vector<T, SceneAllocator<T>>;

constexpr uint8_t kEntityFlagSpawnedDynamically = 1u << 0;
constexpr uint8_t kEntityFlagHasMeshRenderer    = 1u << 1;
constexpr uint8_t kEntityFlagVisible            = 1u << 2;
constexpr uint8_t kEntityFlagCastShadows        = 1u << 3;
constexpr uint8_t kEntityFlagsValidMask         = 0x0Fu;

constexpr uint16_t kCompBitTransform           = 1u << 0;
constexpr uint16_t kCompBitRigidBody           = 1u << 1;
constexpr uint16_t kCompBitCollider            = 1u << 2;
constexpr uint16_t kCompBitCharacterController = 1u << 3;
constexpr uint16_t kCompBitSkinnedMesh         = 1u << 4;
constexpr uint16_t kCompBitAudioSource         = 1u << 5;
constexpr uint16_t kCompBitParticleEmitter     = 1u << 6;
constexpr uint16_t kCompBitNavAgent            = 1u << 7;
constexpr uint16_t kCompBitScript              = 1u << 8;
constexpr uint16_t kCompBitAiAgent             = 1u << 9;
constexpr uint16_t kCompBitCloth               = 1u << 10;
constexpr uint16_t kCompBitHair                = 1u << 11;
constexpr uint16_t kCompValidMask              = 0x0FFFu;

constexpr uint8_t kCustomTagBool   = 0u;
constexpr uint8_t kCustomTagInt64  = 1u;
constexpr uint8_t kCustomTagDouble = 2u;
constexpr uint8_t kCustomTagString = 3u;
constexpr uint8_t kCustomTagVec3   = 4u;
constexpr uint32_t kSequenceSectionTag = 0x31514553u; // "SEQ1"

constexpr double kMinValidFixedDt = 1e-4;
constexpr double kMaxValidFixedDt = 1.0;
constexpr float kMaxValidTimeScale = 16.0f;
constexpr float kMaxValidCoordAbs = 1e7f;
constexpr float kMaxValidScaleAbs = 1e6f;

[[nodiscard]] bool is_finite_f(float v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] bool is_finite_d(double v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] bool is_finite_f2(Float2 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

[[nodiscard]] bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool is_finite_v3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool is_valid_quat(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) ||
        !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return false;
    }
    const float len2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::isfinite(len2) && len2 > 1e-8f && len2 < 1e6f;
}

[[nodiscard]] float canonical_f32(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

[[nodiscard]] double canonical_f64(double v) noexcept {
    return (v == 0.0) ? 0.0 : v;
}

void write_u8(SceneVector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

void write_u16_le(SceneVector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void write_u32_le(SceneVector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void write_i32_le(SceneVector<uint8_t>& out, int32_t v) {
    write_u32_le(out, std::bit_cast<uint32_t>(v));
}

void write_u64_le(SceneVector<uint8_t>& out, uint64_t v) {
    for (unsigned s = 0u; s < 64u; s += 8u) {
        out.push_back(static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

void write_i64_le(SceneVector<uint8_t>& out, int64_t v) {
    write_u64_le(out, std::bit_cast<uint64_t>(v));
}

void write_f32_le(SceneVector<uint8_t>& out, float v) {
    write_u32_le(out, std::bit_cast<uint32_t>(canonical_f32(v)));
}

void write_f64_le(SceneVector<uint8_t>& out, double v) {
    write_u64_le(out, std::bit_cast<uint64_t>(canonical_f64(v)));
}

void write_f2_le(SceneVector<uint8_t>& out, Float2 v) {
    write_f32_le(out, v.x);
    write_f32_le(out, v.y);
}

void write_f3_le(SceneVector<uint8_t>& out, Float3 v) {
    write_f32_le(out, v.x);
    write_f32_le(out, v.y);
    write_f32_le(out, v.z);
}

void write_quat_le(SceneVector<uint8_t>& out, Quat q) {
    write_f32_le(out, q.x);
    write_f32_le(out, q.y);
    write_f32_le(out, q.z);
    write_f32_le(out, q.w);
}

void write_entity_id_le(SceneVector<uint8_t>& out, EntityId id) {
    write_u64_le(out, id.hi);
    write_u64_le(out, id.lo);
}

void write_string_le(SceneVector<uint8_t>& out, std::string_view s) {
    write_u32_le(out, static_cast<uint32_t>(s.size()));
    if (!s.empty()) {
        const auto* p = reinterpret_cast<const uint8_t*>(s.data());
        out.insert(out.end(), p, p + s.size());
    }
}

struct ByteReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    [[nodiscard]] size_t remaining() const noexcept {
        return (pos <= size) ? (size - pos) : 0u;
    }

    [[nodiscard]] bool has_at_least(size_t count, size_t min_elem_bytes) const noexcept {
        size_t need = 0;
        if (!core::checked_mul(count, min_elem_bytes, need)) {
            return false;
        }
        return need <= remaining();
    }

    [[nodiscard]] bool read_bytes(void* dst, size_t n) noexcept {
        if (n > remaining()) {
            return false;
        }
        if (n > 0u) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }

    [[nodiscard]] bool read_u8(uint8_t& out) noexcept {
        if (remaining() < 1u) return false;
        out = data[pos++];
        return true;
    }

    [[nodiscard]] bool read_bool(bool& out) noexcept {
        uint8_t b = 0;
        if (!read_u8(b) || b > 1u) return false;
        out = (b != 0u);
        return true;
    }

    [[nodiscard]] bool read_u16_le(uint16_t& out) noexcept {
        if (remaining() < 2u) return false;
        out = static_cast<uint16_t>(
            static_cast<uint16_t>(data[pos]) |
            (static_cast<uint16_t>(data[pos + 1]) << 8u));
        pos += 2u;
        return true;
    }

    [[nodiscard]] bool read_u32_le(uint32_t& out) noexcept {
        if (remaining() < 4u) return false;
        out = static_cast<uint32_t>(data[pos]) |
              (static_cast<uint32_t>(data[pos + 1]) << 8u) |
              (static_cast<uint32_t>(data[pos + 2]) << 16u) |
              (static_cast<uint32_t>(data[pos + 3]) << 24u);
        pos += 4u;
        return true;
    }

    [[nodiscard]] bool read_i32_le(int32_t& out) noexcept {
        uint32_t bits = 0;
        if (!read_u32_le(bits)) return false;
        out = std::bit_cast<int32_t>(bits);
        return true;
    }

    [[nodiscard]] bool read_u64_le(uint64_t& out) noexcept {
        if (remaining() < 8u) return false;
        uint64_t v = 0;
        for (size_t idx = 0; idx < 8u; ++idx) {
            v |= static_cast<uint64_t>(data[pos + idx]) << (idx * 8u);
        }
        pos += 8u;
        out = v;
        return true;
    }

    [[nodiscard]] bool read_i64_le(int64_t& out) noexcept {
        uint64_t bits = 0;
        if (!read_u64_le(bits)) return false;
        out = std::bit_cast<int64_t>(bits);
        return true;
    }

    [[nodiscard]] bool read_f32_le(float& out) noexcept {
        uint32_t bits = 0;
        if (!read_u32_le(bits)) return false;
        const float val = std::bit_cast<float>(bits);
        if (!std::isfinite(val)) return false;
        out = canonical_f32(val);
        return true;
    }

    [[nodiscard]] bool read_f64_le(double& out) noexcept {
        uint64_t bits = 0;
        if (!read_u64_le(bits)) return false;
        const double val = std::bit_cast<double>(bits);
        if (!std::isfinite(val)) return false;
        out = canonical_f64(val);
        return true;
    }

    [[nodiscard]] bool read_f2_le(Float2& out) noexcept {
        return read_f32_le(out.x) && read_f32_le(out.y);
    }

    [[nodiscard]] bool read_f3_le(Float3& out) noexcept {
        return read_f32_le(out.x) && read_f32_le(out.y) && read_f32_le(out.z);
    }

    [[nodiscard]] bool read_quat_le(Quat& out) noexcept {
        return read_f32_le(out.x) && read_f32_le(out.y) &&
               read_f32_le(out.z) && read_f32_le(out.w);
    }

    [[nodiscard]] bool read_entity_id_le(EntityId& out) noexcept {
        return read_u64_le(out.hi) && read_u64_le(out.lo);
    }

    [[nodiscard]] bool read_string_le(std::string& out, uint32_t max_len = kMaxSaveStringBytes) {
        uint32_t len = 0;
        if (!read_u32_le(len) || len > max_len || len > remaining()) {
            return false;
        }
        out.resize(len);
        if (len > 0u) {
            std::memcpy(out.data(), data + pos, len);
            pos += len;
        }
        return true;
    }
};

// Canonicalize container ordering and -0.0 floats so binary & JSON produce identical payloads.
void canonicalize_save_copy(SaveGameData& data) {
    data.meta.sim_time = canonical_f64(data.meta.sim_time);
    data.meta.fixed_dt = canonical_f64(data.meta.fixed_dt);
    data.meta.time_scale = canonical_f32(data.meta.time_scale);
    data.meta.clock_accumulator = canonical_f64(data.meta.clock_accumulator);
    data.meta.gravity = Float3{
        canonical_f32(data.meta.gravity.x),
        canonical_f32(data.meta.gravity.y),
        canonical_f32(data.meta.gravity.z)
    };
    data.meta.streaming_source_pos = Float3{
        canonical_f32(data.meta.streaming_source_pos.x),
        canonical_f32(data.meta.streaming_source_pos.y),
        canonical_f32(data.meta.streaming_source_pos.z)
    };
    std::sort(data.meta.loaded_stream_cells.begin(), data.meta.loaded_stream_cells.end());
    data.meta.loaded_stream_cells.erase(
        std::unique(data.meta.loaded_stream_cells.begin(), data.meta.loaded_stream_cells.end()),
        data.meta.loaded_stream_cells.end());
    if (data.meta.active_sequence) {
        auto& sq = *data.meta.active_sequence;
        sq.time_sec = canonical_f32(sq.time_sec);
        sq.playback_rate = canonical_f32(sq.playback_rate);
        std::sort(sq.camera_backups.begin(), sq.camera_backups.end(),
                  [](const SaveSequenceCameraBackup& a, const SaveSequenceCameraBackup& b) noexcept {
                      return a.name < b.name;
                  });
        for (SaveSequenceCameraBackup& cb : sq.camera_backups) {
            cb.position = Float3{canonical_f32(cb.position.x), canonical_f32(cb.position.y), canonical_f32(cb.position.z)};
            cb.rotation = Quat{canonical_f32(cb.rotation.x), canonical_f32(cb.rotation.y),
                               canonical_f32(cb.rotation.z), canonical_f32(cb.rotation.w)};
            cb.scale = Float3{canonical_f32(cb.scale.x), canonical_f32(cb.scale.y), canonical_f32(cb.scale.z)};
            cb.fov_y_deg = canonical_f32(cb.fov_y_deg);
            cb.near_z = canonical_f32(cb.near_z);
            cb.far_z = canonical_f32(cb.far_z);
        }
    }

    std::sort(data.entities.begin(), data.entities.end(),
              [](const SaveEntitySnapshot& a, const SaveEntitySnapshot& b) noexcept {
                  return a.id < b.id;
              });
    for (SaveEntitySnapshot& ent : data.entities) {
        if (ent.skinned_mesh) {
            std::sort(ent.skinned_mesh->layers.begin(), ent.skinned_mesh->layers.end(),
                      [](const SaveAnimLayerState& a, const SaveAnimLayerState& b) noexcept {
                          return a.layer_index < b.layer_index;
                      });
        }
        if (ent.script) {
            std::sort(ent.script->vm_vars.begin(), ent.script->vm_vars.end(),
                      [](const SaveScriptVmVar& a, const SaveScriptVmVar& b) noexcept {
                          if (a.name_hash != b.name_hash) return a.name_hash < b.name_hash;
                          return a.reg_idx < b.reg_idx;
                      });
        }
        if (ent.ai_agent) {
            std::sort(ent.ai_agent->blackboard.begin(), ent.ai_agent->blackboard.end(),
                      [](const SaveBlackboardEntry& a, const SaveBlackboardEntry& b) noexcept {
                          return a.key < b.key;
                      });
            std::sort(ent.ai_agent->bt_memory.begin(), ent.ai_agent->bt_memory.end(),
                      [](const SaveBtNodeMemory& a, const SaveBtNodeMemory& b) noexcept {
                          return a.node_id < b.node_id;
                      });
            std::sort(ent.ai_agent->memories.begin(), ent.ai_agent->memories.end(),
                      [](const SavePerceivedStimulus& a, const SavePerceivedStimulus& b) noexcept {
                          if (a.target_id != b.target_id) return a.target_id < b.target_id;
                          return a.kind < b.kind;
                      });
        }
    }

    std::sort(data.despawned_entities.begin(), data.despawned_entities.end());
    data.despawned_entities.erase(
        std::unique(data.despawned_entities.begin(), data.despawned_entities.end()),
        data.despawned_entities.end());

    std::sort(data.physics_manifolds.begin(), data.physics_manifolds.end(),
              [](const SavePhysicsManifold& a, const SavePhysicsManifold& b) noexcept {
                  if (a.entity_a != b.entity_a) return a.entity_a < b.entity_a;
                  return a.entity_b < b.entity_b;
              });
}

Status encode_payload(const SaveGameData& input, SceneVector<uint8_t>& out) {
    SaveGameData data = input;
    canonicalize_save_copy(data);

    out.clear();
    out.reserve(512u + data.entities.size() * 96u);

    // 1. WorldMeta
    write_string_le(out, data.meta.scene_uri);
    write_u32_le(out, data.meta.scene_schema_version);
    write_f64_le(out, data.meta.sim_time);
    write_u64_le(out, data.meta.fixed_tick);
    write_f64_le(out, data.meta.fixed_dt);
    write_f32_le(out, data.meta.time_scale);
    write_f64_le(out, data.meta.clock_accumulator);
    write_u64_le(out, data.meta.render_frame);
    write_u8(out, data.meta.paused ? 1u : 0u);
    write_u64_le(out, data.meta.rng_seed);
    write_f3_le(out, data.meta.gravity);
    write_u8(out, data.meta.has_streaming_source ? 1u : 0u);
    write_f3_le(out, data.meta.streaming_source_pos);
    write_u32_le(out, static_cast<uint32_t>(data.meta.loaded_stream_cells.size()));
    for (const GridCoord& gc : data.meta.loaded_stream_cells) {
        write_i32_le(out, gc.x);
        write_i32_le(out, gc.z);
    }

    // 2. SaveCustomBag (std::map is already sorted by key)
    write_u32_le(out, static_cast<uint32_t>(data.custom_bag.size()));
    for (const auto& [key, val] : data.custom_bag.entries()) {
        write_string_le(out, key);
        if (const auto* b = std::get_if<bool>(&val)) {
            write_u8(out, kCustomTagBool);
            write_u8(out, *b ? 1u : 0u);
        } else if (const auto* i64 = std::get_if<int64_t>(&val)) {
            write_u8(out, kCustomTagInt64);
            write_i64_le(out, *i64);
        } else if (const auto* d = std::get_if<double>(&val)) {
            write_u8(out, kCustomTagDouble);
            write_f64_le(out, *d);
        } else if (const auto* s = std::get_if<std::string>(&val)) {
            write_u8(out, kCustomTagString);
            write_string_le(out, *s);
        } else if (const auto* v3 = std::get_if<Vec3>(&val)) {
            write_u8(out, kCustomTagVec3);
            write_f3_le(out, v3->to_float3());
        } else {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown SaveCustomValue variant"));
        }
    }

    // 3. Entities
    write_u32_le(out, static_cast<uint32_t>(data.entities.size()));
    for (const SaveEntitySnapshot& ent : data.entities) {
        write_entity_id_le(out, ent.id);
        write_string_le(out, ent.name);
        write_entity_id_le(out, ent.parent_id);

        uint8_t flags = 0u;
        if (ent.spawned_dynamically) flags |= kEntityFlagSpawnedDynamically;
        if (ent.has_mesh_renderer)   flags |= kEntityFlagHasMeshRenderer;
        if (ent.visible)             flags |= kEntityFlagVisible;
        if (ent.cast_shadows)        flags |= kEntityFlagCastShadows;
        write_u8(out, flags);
        write_u64_le(out, ent.mesh_asset_id);

        uint16_t comp_mask = 0u;
        if (ent.transform)            comp_mask |= kCompBitTransform;
        if (ent.rigid_body)           comp_mask |= kCompBitRigidBody;
        if (ent.collider)             comp_mask |= kCompBitCollider;
        if (ent.character_controller) comp_mask |= kCompBitCharacterController;
        if (ent.skinned_mesh)         comp_mask |= kCompBitSkinnedMesh;
        if (ent.audio_source)         comp_mask |= kCompBitAudioSource;
        if (ent.particle_emitter)     comp_mask |= kCompBitParticleEmitter;
        if (ent.nav_agent)            comp_mask |= kCompBitNavAgent;
        if (ent.script)               comp_mask |= kCompBitScript;
        if (ent.ai_agent)             comp_mask |= kCompBitAiAgent;
        if (ent.cloth)                comp_mask |= kCompBitCloth;
        if (ent.hair)                 comp_mask |= kCompBitHair;
        write_u16_le(out, comp_mask);

        if (ent.transform) {
            write_f3_le(out, ent.transform->position);
            write_quat_le(out, ent.transform->rotation);
            write_f3_le(out, ent.transform->scale);
        }
        if (ent.rigid_body) {
            const auto& rb = *ent.rigid_body;
            write_u8(out, static_cast<uint8_t>(rb.type));
            write_f32_le(out, rb.mass);
            write_f32_le(out, rb.restitution);
            write_f32_le(out, rb.friction);
            write_f32_le(out, rb.linear_damping);
            write_f32_le(out, rb.angular_damping);
            write_f3_le(out, rb.linear_velocity);
            write_f3_le(out, rb.angular_velocity);
            write_u8(out, rb.sleeping ? 1u : 0u);
            write_f32_le(out, rb.sleep_timer);
        }
        if (ent.collider) {
            const auto& c = *ent.collider;
            write_u8(out, static_cast<uint8_t>(c.shape));
            write_f3_le(out, c.half_extents);
            write_f32_le(out, c.radius);
            write_f32_le(out, c.half_height);
            write_f3_le(out, c.plane_normal);
            write_f32_le(out, c.plane_offset);
            write_u32_le(out, c.collision_layer);
            write_u32_le(out, c.collision_mask);
            write_u8(out, c.is_trigger ? 1u : 0u);
            write_u8(out, c.enable_ccd ? 1u : 0u);
        }
        if (ent.character_controller) {
            const auto& cc = *ent.character_controller;
            write_f32_le(out, cc.radius);
            write_f32_le(out, cc.half_height);
            write_f32_le(out, cc.max_slope_deg);
            write_f32_le(out, cc.step_height);
            write_f32_le(out, cc.skin_width);
            write_u32_le(out, cc.collision_layer);
            write_u32_le(out, cc.collision_mask);
            write_f3_le(out, cc.velocity);
            write_f3_le(out, cc.ground_normal);
            write_u8(out, cc.grounded ? 1u : 0u);
            write_u8(out, cc.hit_ceiling ? 1u : 0u);
            write_u8(out, cc.hit_wall ? 1u : 0u);
            write_u8(out, cc.stepped_up ? 1u : 0u);
        }
        if (ent.skinned_mesh) {
            const auto& sk = *ent.skinned_mesh;
            write_u64_le(out, sk.skeleton_asset_id);
            write_u32_le(out, sk.active_clip_index);
            write_f32_le(out, sk.time_sec);
            write_f32_le(out, sk.speed);
            write_u8(out, sk.playing ? 1u : 0u);
            write_u8(out, sk.looping ? 1u : 0u);
            write_u32_le(out, static_cast<uint32_t>(sk.layers.size()));
            for (const SaveAnimLayerState& lyr : sk.layers) {
                write_u32_le(out, lyr.layer_index);
                write_u32_le(out, lyr.clip_index);
                write_f32_le(out, lyr.time_sec);
                write_f32_le(out, lyr.speed);
                write_f32_le(out, lyr.weight);
                write_u8(out, lyr.playing ? 1u : 0u);
                write_u8(out, lyr.looping ? 1u : 0u);
                write_f32_le(out, lyr.param_1d);
                write_f2_le(out, lyr.param_2d);
                write_f32_le(out, lyr.blend_phase);
            }
        }
        if (ent.audio_source) {
            const auto& au = *ent.audio_source;
            write_u64_le(out, au.clip_id);
            write_f32_le(out, au.volume);
            write_f32_le(out, au.pitch);
            write_f32_le(out, au.min_distance);
            write_f32_le(out, au.max_distance);
            write_u8(out, au.looping ? 1u : 0u);
            write_u8(out, au.spatial ? 1u : 0u);
            write_u8(out, au.playing ? 1u : 0u);
            write_u8(out, au.streamed ? 1u : 0u);
        }
        if (ent.particle_emitter) {
            const auto& pe = *ent.particle_emitter;
            write_u32_le(out, pe.seed);
            write_u32_le(out, pe.max_particles);
            write_f32_le(out, pe.spawn_rate);
            write_u32_le(out, pe.burst_count);
            write_f32_le(out, pe.burst_interval);
            write_u8(out, pe.looping ? 1u : 0u);
            write_u8(out, pe.enabled ? 1u : 0u);
        }
        if (ent.nav_agent) {
            const auto& na = *ent.nav_agent;
            write_f32_le(out, na.radius);
            write_f32_le(out, na.height);
            write_f32_le(out, na.max_speed);
            write_f32_le(out, na.max_acceleration);
            write_f3_le(out, na.target);
            write_u8(out, na.has_target ? 1u : 0u);
            write_u8(out, na.enabled ? 1u : 0u);
        }
        if (ent.script) {
            const auto& sc = *ent.script;
            write_u64_le(out, sc.script_id);
            write_string_le(out, sc.script_uri);
            write_u8(out, sc.is_native_module ? 1u : 0u);
            write_u8(out, sc.enabled ? 1u : 0u);
            write_u8(out, sc.vm_initialized ? 1u : 0u);
            write_u32_le(out, static_cast<uint32_t>(sc.vm_vars.size()));
            for (const SaveScriptVmVar& sv : sc.vm_vars) {
                write_u64_le(out, sv.name_hash);
                write_u16_le(out, sv.reg_idx);
                write_f32_le(out, sv.value);
            }
            write_u32_le(out, static_cast<uint32_t>(sc.vm_registers.size()));
            for (float rv : sc.vm_registers) {
                write_f32_le(out, rv);
            }
            write_u32_le(out, static_cast<uint32_t>(sc.native_state.size()));
            if (!sc.native_state.empty()) {
                out.insert(out.end(), sc.native_state.begin(), sc.native_state.end());
            }
        }
        if (ent.ai_agent) {
            const auto& ai = *ent.ai_agent;
            write_u64_le(out, ai.bt_asset_id);
            write_f32_le(out, ai.sight_range);
            write_f32_le(out, ai.fov_deg);
            write_f32_le(out, ai.eye_height);
            write_f32_le(out, ai.hearing_range);
            write_f32_le(out, ai.hearing_threshold);
            write_f32_le(out, ai.memory_duration_sec);
            write_u32_le(out, ai.los_collision_mask);
            write_u32_le(out, ai.team_id);
            write_f3_le(out, ai.patrol_a);
            write_f3_le(out, ai.patrol_b);
            write_u8(out, ai.has_patrol ? 1u : 0u);
            write_u8(out, ai.enabled ? 1u : 0u);

            write_u32_le(out, static_cast<uint32_t>(ai.blackboard.size()));
            for (const SaveBlackboardEntry& be : ai.blackboard) {
                write_string_le(out, be.key);
                write_u8(out, be.value_type);
                write_u8(out, be.dirty ? 1u : 0u);
                switch (be.value_type) {
                    case 1u: write_u8(out, be.bool_val ? 1u : 0u); break;
                    case 2u: write_u32_le(out, static_cast<uint32_t>(be.int_val)); break;
                    case 3u: write_f32_le(out, be.float_val); break;
                    case 4u: write_f3_le(out, be.vec3_val); break;
                    case 5u: write_entity_id_le(out, be.entity_val); break;
                    case 6u: write_string_le(out, be.string_val); break;
                    default: break;
                }
            }
            write_u32_le(out, static_cast<uint32_t>(ai.bt_memory.size()));
            for (const SaveBtNodeMemory& bm : ai.bt_memory) {
                write_u32_le(out, bm.node_id);
                write_u32_le(out, bm.active_child);
                write_u32_le(out, bm.repeat_done);
                write_f32_le(out, bm.elapsed_sec);
                write_f32_le(out, bm.cooldown_remaining);
                write_u8(out, bm.last_status);
                write_u8(out, bm.started ? 1u : 0u);
            }
            write_u32_le(out, static_cast<uint32_t>(ai.memories.size()));
            for (const SavePerceivedStimulus& pm : ai.memories) {
                write_entity_id_le(out, pm.target_id);
                write_f3_le(out, pm.last_known_pos);
                write_u8(out, pm.kind);
                write_f32_le(out, pm.strength);
                write_f32_le(out, pm.threat_multiplier);
                write_f32_le(out, pm.threat_score);
                write_f32_le(out, pm.age_sec);
                write_u8(out, pm.currently_sensed ? 1u : 0u);
            }
        }
        if (ent.cloth) {
            const auto& cl = *ent.cloth;
            write_u32_le(out, cl.cols);
            write_u32_le(out, cl.rows);
            write_f32_le(out, cl.width);
            write_f32_le(out, cl.height);
            write_f32_le(out, cl.bottom_width);
            write_u8(out, cl.pin_mode);
            write_u8(out, cl.use_gpu_compute ? 1u : 0u);
            write_u8(out, cl.visible ? 1u : 0u);
            write_u8(out, cl.cast_shadows ? 1u : 0u);
            write_u8(out, cl.enabled ? 1u : 0u);
            write_f32_le(out, cl.sim_time);
            write_u64_le(out, cl.step_count);
            write_u32_le(out, cl.torn_edge_count);
            write_u32_le(out, cl.torn_triangle_count);
            write_u32_le(out, static_cast<uint32_t>(cl.positions.size()));
            for (const Float3& v : cl.positions) write_f3_le(out, v);
            for (const Float3& v : cl.prev_positions) write_f3_le(out, v);
            for (const Float3& v : cl.velocities) write_f3_le(out, v);
            for (float im : cl.inv_masses) write_f32_le(out, im);
            write_u32_le(out, static_cast<uint32_t>(cl.stretch_active.size()));
            for (uint8_t a : cl.stretch_active) write_u8(out, a);
            write_u32_le(out, static_cast<uint32_t>(cl.bend_active.size()));
            for (uint8_t a : cl.bend_active) write_u8(out, a);
            write_u32_le(out, static_cast<uint32_t>(cl.tri_torn.size()));
            for (uint8_t a : cl.tri_torn) write_u8(out, a);
            write_u32_le(out, static_cast<uint32_t>(cl.bone_pins.size()));
            for (const SaveClothBonePin& bp : cl.bone_pins) {
                write_u32_le(out, bp.vertex_index);
                write_u32_le(out, bp.bone_index);
                write_f3_le(out, bp.local_offset);
            }
        }
        if (ent.hair) {
            const auto& hr = *ent.hair;
            write_u32_le(out, hr.guide_strand_count);
            write_u32_le(out, hr.points_per_strand);
            write_u32_le(out, hr.child_strands_per_guide);
            write_u32_le(out, hr.spline_subdivisions);
            write_f32_le(out, hr.strand_length);
            write_u8(out, hr.use_gpu_compute ? 1u : 0u);
            write_u8(out, hr.visible ? 1u : 0u);
            write_u8(out, hr.cast_shadows ? 1u : 0u);
            write_u8(out, hr.enabled ? 1u : 0u);
            write_f32_le(out, hr.sim_time);
            write_u64_le(out, hr.step_count);
            write_u32_le(out, static_cast<uint32_t>(hr.positions.size()));
            for (const Float3& v : hr.positions) write_f3_le(out, v);
            for (const Float3& v : hr.prev_positions) write_f3_le(out, v);
            for (const Float3& v : hr.prev_frame_positions) write_f3_le(out, v);
            for (const Float3& v : hr.velocities) write_f3_le(out, v);
        }
    }

    // 4. Despawned entities
    write_u32_le(out, static_cast<uint32_t>(data.despawned_entities.size()));
    for (const EntityId& did : data.despawned_entities) {
        write_entity_id_le(out, did);
    }

    // 5. Physics warm-start manifolds
    write_u32_le(out, static_cast<uint32_t>(data.physics_manifolds.size()));
    for (const SavePhysicsManifold& m : data.physics_manifolds) {
        write_entity_id_le(out, m.entity_a);
        write_entity_id_le(out, m.entity_b);
        write_f3_le(out, m.normal);
        write_f3_le(out, m.t1);
        write_f3_le(out, m.t2);
        write_u32_le(out, m.point_count);
        for (uint32_t pi = 0u; pi < m.point_count; ++pi) {
            const auto& pt = m.points[pi];
            write_f3_le(out, pt.position);
            write_u32_le(out, pt.feature_id);
            write_f32_le(out, pt.normal_impulse);
            write_f32_le(out, pt.tangent_impulse_0);
            write_f32_le(out, pt.tangent_impulse_1);
        }
    }

    // 6. Optional active cinematic sequence state (backward-compatible tagged trailing block)
    if (data.meta.active_sequence) {
        const SaveSequenceState& sq = *data.meta.active_sequence;
        write_u32_le(out, kSequenceSectionTag);
        write_string_le(out, sq.sequence_uri);
        write_string_le(out, sq.sequence_name);
        write_f32_le(out, sq.time_sec);
        write_f32_le(out, sq.playback_rate);
        write_u8(out, sq.playing ? 1u : 0u);
        write_u8(out, sq.paused ? 1u : 0u);
        write_u8(out, sq.loop ? 1u : 0u);
        write_u8(out, sq.start_cues_fired ? 1u : 0u);
        write_u8(out, sq.camera_overridden ? 1u : 0u);
        write_u8(out, sq.camera_restored ? 1u : 0u);
        write_u32_le(out, sq.cues_fired_total);
        write_u32_le(out, static_cast<uint32_t>(sq.camera_backups.size()));
        for (const SaveSequenceCameraBackup& cb : sq.camera_backups) {
            write_string_le(out, cb.name);
            write_f3_le(out, cb.position);
            write_quat_le(out, cb.rotation);
            write_f3_le(out, cb.scale);
            write_f32_le(out, cb.fov_y_deg);
            write_f32_le(out, cb.near_z);
            write_f32_le(out, cb.far_z);
            write_u8(out, cb.primary ? 1u : 0u);
        }
    }

    if (static_cast<uint64_t>(out.size()) > kMaxSavePayloadBytes) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError, "Encoded save payload exceeds maximum allowed size"));
    }
    return {};
}

Status decode_payload(std::span<const uint8_t> payload, SaveGameData& out) {
    ByteReader r{payload.data(), payload.size(), 0u};

    auto fail = [](std::string_view msg) -> Status {
        return std::unexpected(make_error(ErrorCode::ParseError, std::string(msg)));
    };

    // 1. WorldMeta
    if (!r.read_string_le(out.meta.scene_uri) ||
        !r.read_u32_le(out.meta.scene_schema_version) ||
        !r.read_f64_le(out.meta.sim_time) ||
        !r.read_u64_le(out.meta.fixed_tick) ||
        !r.read_f64_le(out.meta.fixed_dt) ||
        !r.read_f32_le(out.meta.time_scale) ||
        !r.read_f64_le(out.meta.clock_accumulator) ||
        !r.read_u64_le(out.meta.render_frame) ||
        !r.read_bool(out.meta.paused) ||
        !r.read_u64_le(out.meta.rng_seed) ||
        !r.read_f3_le(out.meta.gravity) ||
        !r.read_bool(out.meta.has_streaming_source) ||
        !r.read_f3_le(out.meta.streaming_source_pos)) {
        return fail("Corrupt or truncated save world metadata");
    }

    uint32_t stream_cell_count = 0;
    if (!r.read_u32_le(stream_cell_count) ||
        stream_cell_count > kMaxSaveStreamCells ||
        !r.has_at_least(stream_cell_count, 8u)) {
        return fail("Invalid or truncated loaded_stream_cells count");
    }
    out.meta.loaded_stream_cells.resize(stream_cell_count);
    for (uint32_t ci = 0; ci < stream_cell_count; ++ci) {
        if (!r.read_i32_le(out.meta.loaded_stream_cells[ci].x) ||
            !r.read_i32_le(out.meta.loaded_stream_cells[ci].z)) {
            return fail("Truncated loaded_stream_cells entry");
        }
    }

    // 2. SaveCustomBag
    uint32_t custom_count = 0;
    if (!r.read_u32_le(custom_count) ||
        custom_count > kMaxSaveCustomEntries ||
        !r.has_at_least(custom_count, 5u)) {
        return fail("Invalid or truncated custom_bag count");
    }
    out.custom_bag.clear();
    for (uint32_t bi = 0; bi < custom_count; ++bi) {
        std::string key;
        uint8_t tag = 0;
        if (!r.read_string_le(key) || !r.read_u8(tag)) {
            return fail("Truncated custom_bag entry");
        }
        switch (tag) {
            case kCustomTagBool: {
                bool bv = false;
                if (!r.read_bool(bv)) return fail("Corrupt bool in custom_bag");
                out.custom_bag.set_bool(std::move(key), bv);
                break;
            }
            case kCustomTagInt64: {
                int64_t iv = 0;
                if (!r.read_i64_le(iv)) return fail("Truncated int64 in custom_bag");
                out.custom_bag.set_int(std::move(key), iv);
                break;
            }
            case kCustomTagDouble: {
                double dv = 0.0;
                if (!r.read_f64_le(dv)) return fail("Corrupt double in custom_bag");
                out.custom_bag.set_double(std::move(key), dv);
                break;
            }
            case kCustomTagString: {
                std::string sv;
                if (!r.read_string_le(sv)) return fail("Truncated string in custom_bag");
                out.custom_bag.set_string(std::move(key), std::move(sv));
                break;
            }
            case kCustomTagVec3: {
                Float3 v3{};
                if (!r.read_f3_le(v3)) return fail("Corrupt Vec3 in custom_bag");
                out.custom_bag.set_vec3(std::move(key), Vec3(v3));
                break;
            }
            default:
                return fail("Unknown SaveCustomBag value tag");
        }
    }

    // 3. Entities
    uint32_t ent_count = 0;
    if (!r.read_u32_le(ent_count) ||
        ent_count > kMaxSaveEntities ||
        !r.has_at_least(ent_count, 47u)) {
        return fail("Invalid or truncated save entity count");
    }
    out.entities.clear();
    out.entities.reserve(ent_count);
    for (uint32_t ei = 0; ei < ent_count; ++ei) {
        SaveEntitySnapshot ent{};
        uint8_t flags = 0;
        uint16_t comp_mask = 0;
        if (!r.read_entity_id_le(ent.id) ||
            !r.read_string_le(ent.name) ||
            !r.read_entity_id_le(ent.parent_id) ||
            !r.read_u8(flags) ||
            !r.read_u64_le(ent.mesh_asset_id) ||
            !r.read_u16_le(comp_mask)) {
            return fail("Truncated entity header in save payload");
        }
        if ((flags & ~kEntityFlagsValidMask) != 0u) {
            return fail("Unknown entity flags bits in save payload");
        }
        if ((comp_mask & ~kCompValidMask) != 0u) {
            return fail("Unknown component bitmask bits in save payload");
        }
        ent.spawned_dynamically = (flags & kEntityFlagSpawnedDynamically) != 0u;
        ent.has_mesh_renderer   = (flags & kEntityFlagHasMeshRenderer) != 0u;
        ent.visible             = (flags & kEntityFlagVisible) != 0u;
        ent.cast_shadows        = (flags & kEntityFlagCastShadows) != 0u;

        if ((comp_mask & kCompBitTransform) != 0u) {
            SaveTransformState tf{};
            if (!r.read_f3_le(tf.position) || !r.read_quat_le(tf.rotation) || !r.read_f3_le(tf.scale)) {
                return fail("Corrupt TransformComponent in save payload");
            }
            ent.transform = tf;
        }
        if ((comp_mask & kCompBitRigidBody) != 0u) {
            SaveRigidBodyState rb{};
            uint8_t btype = 0;
            if (!r.read_u8(btype) || btype > static_cast<uint8_t>(ecs::BodyType::Kinematic) ||
                !r.read_f32_le(rb.mass) ||
                !r.read_f32_le(rb.restitution) ||
                !r.read_f32_le(rb.friction) ||
                !r.read_f32_le(rb.linear_damping) ||
                !r.read_f32_le(rb.angular_damping) ||
                !r.read_f3_le(rb.linear_velocity) ||
                !r.read_f3_le(rb.angular_velocity) ||
                !r.read_bool(rb.sleeping) ||
                !r.read_f32_le(rb.sleep_timer)) {
                return fail("Corrupt RigidBodyDescComponent in save payload");
            }
            rb.type = static_cast<ecs::BodyType>(btype);
            ent.rigid_body = rb;
        }
        if ((comp_mask & kCompBitCollider) != 0u) {
            SaveColliderState col{};
            uint8_t stype = 0;
            if (!r.read_u8(stype) || stype > static_cast<uint8_t>(ecs::ShapeType::Heightfield) ||
                !r.read_f3_le(col.half_extents) ||
                !r.read_f32_le(col.radius) ||
                !r.read_f32_le(col.half_height) ||
                !r.read_f3_le(col.plane_normal) ||
                !r.read_f32_le(col.plane_offset) ||
                !r.read_u32_le(col.collision_layer) ||
                !r.read_u32_le(col.collision_mask) ||
                !r.read_bool(col.is_trigger) ||
                !r.read_bool(col.enable_ccd)) {
                return fail("Corrupt ColliderDescComponent in save payload");
            }
            col.shape = static_cast<ecs::ShapeType>(stype);
            ent.collider = col;
        }
        if ((comp_mask & kCompBitCharacterController) != 0u) {
            SaveCharacterControllerState cc{};
            if (!r.read_f32_le(cc.radius) ||
                !r.read_f32_le(cc.half_height) ||
                !r.read_f32_le(cc.max_slope_deg) ||
                !r.read_f32_le(cc.step_height) ||
                !r.read_f32_le(cc.skin_width) ||
                !r.read_u32_le(cc.collision_layer) ||
                !r.read_u32_le(cc.collision_mask) ||
                !r.read_f3_le(cc.velocity) ||
                !r.read_f3_le(cc.ground_normal) ||
                !r.read_bool(cc.grounded) ||
                !r.read_bool(cc.hit_ceiling) ||
                !r.read_bool(cc.hit_wall) ||
                !r.read_bool(cc.stepped_up)) {
                return fail("Corrupt CharacterControllerComponent in save payload");
            }
            ent.character_controller = cc;
        }
        if ((comp_mask & kCompBitSkinnedMesh) != 0u) {
            SaveSkinnedState sk{};
            uint32_t layer_count = 0;
            if (!r.read_u64_le(sk.skeleton_asset_id) ||
                !r.read_u32_le(sk.active_clip_index) ||
                !r.read_f32_le(sk.time_sec) ||
                !r.read_f32_le(sk.speed) ||
                !r.read_bool(sk.playing) ||
                !r.read_bool(sk.looping) ||
                !r.read_u32_le(layer_count) ||
                layer_count > kMaxSaveAnimLayers ||
                !r.has_at_least(layer_count, 38u)) {
                return fail("Corrupt SkinnedMeshComponent in save payload");
            }
            sk.layers.resize(layer_count);
            for (uint32_t li = 0; li < layer_count; ++li) {
                SaveAnimLayerState& lyr = sk.layers[li];
                if (!r.read_u32_le(lyr.layer_index) ||
                    !r.read_u32_le(lyr.clip_index) ||
                    !r.read_f32_le(lyr.time_sec) ||
                    !r.read_f32_le(lyr.speed) ||
                    !r.read_f32_le(lyr.weight) ||
                    !r.read_bool(lyr.playing) ||
                    !r.read_bool(lyr.looping) ||
                    !r.read_f32_le(lyr.param_1d) ||
                    !r.read_f2_le(lyr.param_2d) ||
                    !r.read_f32_le(lyr.blend_phase)) {
                    return fail("Corrupt AnimLayer in save payload");
                }
            }
            ent.skinned_mesh = std::move(sk);
        }
        if ((comp_mask & kCompBitAudioSource) != 0u) {
            SaveAudioState au{};
            if (!r.read_u64_le(au.clip_id) ||
                !r.read_f32_le(au.volume) ||
                !r.read_f32_le(au.pitch) ||
                !r.read_f32_le(au.min_distance) ||
                !r.read_f32_le(au.max_distance) ||
                !r.read_bool(au.looping) ||
                !r.read_bool(au.spatial) ||
                !r.read_bool(au.playing) ||
                !r.read_bool(au.streamed)) {
                return fail("Corrupt AudioSourceComponent in save payload");
            }
            ent.audio_source = au;
        }
        if ((comp_mask & kCompBitParticleEmitter) != 0u) {
            SaveParticleEmitterState pe{};
            if (!r.read_u32_le(pe.seed) ||
                !r.read_u32_le(pe.max_particles) ||
                !r.read_f32_le(pe.spawn_rate) ||
                !r.read_u32_le(pe.burst_count) ||
                !r.read_f32_le(pe.burst_interval) ||
                !r.read_bool(pe.looping) ||
                !r.read_bool(pe.enabled)) {
                return fail("Corrupt ParticleEmitterComponent in save payload");
            }
            ent.particle_emitter = pe;
        }
        if ((comp_mask & kCompBitNavAgent) != 0u) {
            SaveNavAgentState na{};
            if (!r.read_f32_le(na.radius) ||
                !r.read_f32_le(na.height) ||
                !r.read_f32_le(na.max_speed) ||
                !r.read_f32_le(na.max_acceleration) ||
                !r.read_f3_le(na.target) ||
                !r.read_bool(na.has_target) ||
                !r.read_bool(na.enabled)) {
                return fail("Corrupt NavAgentComponent in save payload");
            }
            ent.nav_agent = na;
        }
        if ((comp_mask & kCompBitScript) != 0u) {
            SaveScriptState sc{};
            uint32_t var_count = 0;
            uint32_t reg_count = 0;
            uint32_t blob_len = 0;
            if (!r.read_u64_le(sc.script_id) ||
                !r.read_string_le(sc.script_uri) ||
                !r.read_bool(sc.is_native_module) ||
                !r.read_bool(sc.enabled) ||
                !r.read_bool(sc.vm_initialized) ||
                !r.read_u32_le(var_count) ||
                var_count > kMaxSaveVmVars ||
                !r.has_at_least(var_count, 14u)) {
                return fail("Corrupt ScriptComponent header in save payload");
            }
            sc.vm_vars.resize(var_count);
            for (uint32_t vi = 0; vi < var_count; ++vi) {
                if (!r.read_u64_le(sc.vm_vars[vi].name_hash) ||
                    !r.read_u16_le(sc.vm_vars[vi].reg_idx) ||
                    !r.read_f32_le(sc.vm_vars[vi].value)) {
                    return fail("Corrupt ScriptVmVar in save payload");
                }
            }
            if (!r.read_u32_le(reg_count) ||
                reg_count > kMaxSaveVmRegs ||
                !r.has_at_least(reg_count, 4u)) {
                return fail("Corrupt ScriptVmRegisters count in save payload");
            }
            sc.vm_registers.resize(reg_count);
            for (uint32_t ri = 0; ri < reg_count; ++ri) {
                if (!r.read_f32_le(sc.vm_registers[ri])) {
                    return fail("Corrupt ScriptVmRegister value in save payload");
                }
            }
            if (!r.read_u32_le(blob_len) ||
                blob_len > kMaxSaveBlobBytes ||
                !r.has_at_least(blob_len, 1u)) {
                return fail("Corrupt native script state length in save payload");
            }
            sc.native_state.resize(blob_len);
            if (blob_len > 0u && !r.read_bytes(sc.native_state.data(), blob_len)) {
                return fail("Truncated native script state bytes");
            }
            ent.script = std::move(sc);
        }
        if ((comp_mask & kCompBitAiAgent) != 0u) {
            SaveAiAgentState ai{};
            uint32_t bb_count = 0u;
            uint32_t bt_count = 0u;
            uint32_t mem_count = 0u;
            if (!r.read_u64_le(ai.bt_asset_id) ||
                !r.read_f32_le(ai.sight_range) ||
                !r.read_f32_le(ai.fov_deg) ||
                !r.read_f32_le(ai.eye_height) ||
                !r.read_f32_le(ai.hearing_range) ||
                !r.read_f32_le(ai.hearing_threshold) ||
                !r.read_f32_le(ai.memory_duration_sec) ||
                !r.read_u32_le(ai.los_collision_mask) ||
                !r.read_u32_le(ai.team_id) ||
                !r.read_f3_le(ai.patrol_a) ||
                !r.read_f3_le(ai.patrol_b) ||
                !r.read_bool(ai.has_patrol) ||
                !r.read_bool(ai.enabled) ||
                !r.read_u32_le(bb_count) ||
                bb_count > kMaxSaveBlackboardEntries) {
                return fail("Corrupt AiAgentComponent header in save payload");
            }
            ai.blackboard.resize(bb_count);
            for (uint32_t bi = 0u; bi < bb_count; ++bi) {
                SaveBlackboardEntry& be = ai.blackboard[bi];
                if (!r.read_string_le(be.key) ||
                    !r.read_u8(be.value_type) ||
                    be.value_type > 6u ||
                    !r.read_bool(be.dirty)) {
                    return fail("Corrupt Blackboard entry header in save payload");
                }
                bool val_ok = true;
                switch (be.value_type) {
                    case 0u: break;
                    case 1u: val_ok = r.read_bool(be.bool_val); break;
                    case 2u: val_ok = r.read_i32_le(be.int_val); break;
                    case 3u: val_ok = r.read_f32_le(be.float_val); break;
                    case 4u: val_ok = r.read_f3_le(be.vec3_val); break;
                    case 5u: val_ok = r.read_entity_id_le(be.entity_val); break;
                    case 6u: val_ok = r.read_string_le(be.string_val); break;
                    default: val_ok = false; break;
                }
                if (!val_ok) {
                    return fail("Corrupt Blackboard entry value in save payload");
                }
            }
            if (!r.read_u32_le(bt_count) ||
                bt_count > kMaxSaveBtMemory ||
                !r.has_at_least(bt_count, 22u)) {
                return fail("Corrupt BT memory count in save payload");
            }
            ai.bt_memory.resize(bt_count);
            for (uint32_t mi = 0u; mi < bt_count; ++mi) {
                SaveBtNodeMemory& bm = ai.bt_memory[mi];
                if (!r.read_u32_le(bm.node_id) ||
                    !r.read_u32_le(bm.active_child) ||
                    !r.read_u32_le(bm.repeat_done) ||
                    !r.read_f32_le(bm.elapsed_sec) ||
                    !r.read_f32_le(bm.cooldown_remaining) ||
                    !r.read_u8(bm.last_status) ||
                    !r.read_bool(bm.started)) {
                    return fail("Corrupt BT memory entry in save payload");
                }
            }
            if (!r.read_u32_le(mem_count) ||
                mem_count > kMaxSaveAiMemories ||
                !r.has_at_least(mem_count, 46u)) {
                return fail("Corrupt AI perception memory count in save payload");
            }
            ai.memories.resize(mem_count);
            for (uint32_t pi = 0u; pi < mem_count; ++pi) {
                SavePerceivedStimulus& pm = ai.memories[pi];
                if (!r.read_entity_id_le(pm.target_id) ||
                    !r.read_f3_le(pm.last_known_pos) ||
                    !r.read_u8(pm.kind) ||
                    pm.kind > 1u ||
                    !r.read_f32_le(pm.strength) ||
                    !r.read_f32_le(pm.threat_multiplier) ||
                    !r.read_f32_le(pm.threat_score) ||
                    !r.read_f32_le(pm.age_sec) ||
                    !r.read_bool(pm.currently_sensed)) {
                    return fail("Corrupt AI perception memory entry in save payload");
                }
            }
            ent.ai_agent = std::move(ai);
        }
        if ((comp_mask & kCompBitCloth) != 0u) {
            SaveClothState cl{};
            uint32_t vcount = 0u;
            if (!r.read_u32_le(cl.cols) || !r.read_u32_le(cl.rows) ||
                !r.read_f32_le(cl.width) || !r.read_f32_le(cl.height) ||
                !r.read_f32_le(cl.bottom_width) || !r.read_u8(cl.pin_mode) ||
                !r.read_bool(cl.use_gpu_compute) || !r.read_bool(cl.visible) ||
                !r.read_bool(cl.cast_shadows) || !r.read_bool(cl.enabled) ||
                !r.read_f32_le(cl.sim_time) || !r.read_u64_le(cl.step_count) ||
                !r.read_u32_le(cl.torn_edge_count) || !r.read_u32_le(cl.torn_triangle_count) ||
                !r.read_u32_le(vcount) || vcount > kMaxSaveClothVerts ||
                !r.has_at_least(vcount, 40u)) {
                return fail("Corrupt ClothComponent header in save payload");
            }
            cl.positions.resize(vcount);
            cl.prev_positions.resize(vcount);
            cl.velocities.resize(vcount);
            cl.inv_masses.resize(vcount);
            for (uint32_t i = 0u; i < vcount; ++i) if (!r.read_f3_le(cl.positions[i])) return fail("Truncated cloth positions");
            for (uint32_t i = 0u; i < vcount; ++i) if (!r.read_f3_le(cl.prev_positions[i])) return fail("Truncated cloth prev_positions");
            for (uint32_t i = 0u; i < vcount; ++i) if (!r.read_f3_le(cl.velocities[i])) return fail("Truncated cloth velocities");
            for (uint32_t i = 0u; i < vcount; ++i) if (!r.read_f32_le(cl.inv_masses[i])) return fail("Truncated cloth inv_masses");
            uint32_t sc_n = 0u, bc_n = 0u, tr_n = 0u;
            if (!r.read_u32_le(sc_n) || sc_n > kMaxSaveClothConstraints || !r.has_at_least(sc_n, 1u)) return fail("Corrupt cloth stretch_active");
            cl.stretch_active.resize(sc_n);
            for (uint32_t i = 0u; i < sc_n; ++i) if (!r.read_u8(cl.stretch_active[i])) return fail("Truncated cloth stretch_active");
            if (!r.read_u32_le(bc_n) || bc_n > kMaxSaveClothConstraints || !r.has_at_least(bc_n, 1u)) return fail("Corrupt cloth bend_active");
            cl.bend_active.resize(bc_n);
            for (uint32_t i = 0u; i < bc_n; ++i) if (!r.read_u8(cl.bend_active[i])) return fail("Truncated cloth bend_active");
            if (!r.read_u32_le(tr_n) || tr_n > kMaxSaveClothConstraints || !r.has_at_least(tr_n, 1u)) return fail("Corrupt cloth tri_torn");
            cl.tri_torn.resize(tr_n);
            for (uint32_t i = 0u; i < tr_n; ++i) if (!r.read_u8(cl.tri_torn[i])) return fail("Truncated cloth tri_torn");
            uint32_t bp_n = 0u;
            if (!r.read_u32_le(bp_n) || bp_n > kMaxSaveClothVerts || !r.has_at_least(bp_n, 20u)) return fail("Corrupt cloth bone_pins");
            cl.bone_pins.resize(bp_n);
            for (uint32_t i = 0u; i < bp_n; ++i) {
                if (!r.read_u32_le(cl.bone_pins[i].vertex_index) ||
                    !r.read_u32_le(cl.bone_pins[i].bone_index) ||
                    !r.read_f3_le(cl.bone_pins[i].local_offset)) {
                    return fail("Truncated cloth bone_pin");
                }
            }
            ent.cloth = std::move(cl);
        }
        if ((comp_mask & kCompBitHair) != 0u) {
            SaveHairState hr{};
            uint32_t pcount = 0u;
            if (!r.read_u32_le(hr.guide_strand_count) || !r.read_u32_le(hr.points_per_strand) ||
                !r.read_u32_le(hr.child_strands_per_guide) || !r.read_u32_le(hr.spline_subdivisions) ||
                !r.read_f32_le(hr.strand_length) || !r.read_bool(hr.use_gpu_compute) ||
                !r.read_bool(hr.visible) || !r.read_bool(hr.cast_shadows) || !r.read_bool(hr.enabled) ||
                !r.read_f32_le(hr.sim_time) || !r.read_u64_le(hr.step_count) ||
                !r.read_u32_le(pcount) || pcount > kMaxSaveHairPoints ||
                !r.has_at_least(pcount, 48u)) {
                return fail("Corrupt HairComponent header in save payload");
            }
            hr.positions.resize(pcount);
            hr.prev_positions.resize(pcount);
            hr.prev_frame_positions.resize(pcount);
            hr.velocities.resize(pcount);
            for (uint32_t i = 0u; i < pcount; ++i) if (!r.read_f3_le(hr.positions[i])) return fail("Truncated hair positions");
            for (uint32_t i = 0u; i < pcount; ++i) if (!r.read_f3_le(hr.prev_positions[i])) return fail("Truncated hair prev_positions");
            for (uint32_t i = 0u; i < pcount; ++i) if (!r.read_f3_le(hr.prev_frame_positions[i])) return fail("Truncated hair prev_frame_positions");
            for (uint32_t i = 0u; i < pcount; ++i) if (!r.read_f3_le(hr.velocities[i])) return fail("Truncated hair velocities");
            ent.hair = std::move(hr);
        }

        out.entities.push_back(std::move(ent));
    }

    // 4. Despawned entities
    uint32_t despawn_count = 0;
    if (!r.read_u32_le(despawn_count) ||
        despawn_count > kMaxSaveEntities ||
        !r.has_at_least(despawn_count, 16u)) {
        return fail("Invalid or truncated despawned_entities count");
    }
    out.despawned_entities.resize(despawn_count);
    for (uint32_t di = 0; di < despawn_count; ++di) {
        if (!r.read_entity_id_le(out.despawned_entities[di])) {
            return fail("Truncated despawned entity ID");
        }
    }

    // 5. Physics warm-start manifolds
    uint32_t manifold_count = 0;
    if (!r.read_u32_le(manifold_count) ||
        manifold_count > kMaxSavePhysicsManifolds ||
        !r.has_at_least(manifold_count, 72u)) {
        return fail("Invalid or truncated physics_manifolds count");
    }
    out.physics_manifolds.clear();
    out.physics_manifolds.reserve(manifold_count);
    for (uint32_t mi = 0; mi < manifold_count; ++mi) {
        SavePhysicsManifold m{};
        if (!r.read_entity_id_le(m.entity_a) ||
            !r.read_entity_id_le(m.entity_b) ||
            !r.read_f3_le(m.normal) ||
            !r.read_f3_le(m.t1) ||
            !r.read_f3_le(m.t2) ||
            !r.read_u32_le(m.point_count) ||
            m.point_count > 4u ||
            !r.has_at_least(m.point_count, 28u)) {
            return fail("Corrupt physics manifold in save payload");
        }
        for (uint32_t pi = 0; pi < m.point_count; ++pi) {
            auto& pt = m.points[pi];
            if (!r.read_f3_le(pt.position) ||
                !r.read_u32_le(pt.feature_id) ||
                !r.read_f32_le(pt.normal_impulse) ||
                !r.read_f32_le(pt.tangent_impulse_0) ||
                !r.read_f32_le(pt.tangent_impulse_1)) {
                return fail("Corrupt physics contact point in save payload");
            }
        }
        out.physics_manifolds.push_back(m);
    }

    // 6. Optional active cinematic sequence state (backward-compatible tagged trailing block)
    if (r.remaining() >= 4u) {
        const size_t saved_pos = r.pos;
        uint32_t tag = 0u;
        if (r.read_u32_le(tag) && tag == kSequenceSectionTag) {
            SaveSequenceState sq{};
            uint32_t cam_count = 0u;
            if (!r.read_string_le(sq.sequence_uri) ||
                !r.read_string_le(sq.sequence_name) ||
                !r.read_f32_le(sq.time_sec) ||
                !r.read_f32_le(sq.playback_rate) ||
                !r.read_bool(sq.playing) ||
                !r.read_bool(sq.paused) ||
                !r.read_bool(sq.loop) ||
                !r.read_bool(sq.start_cues_fired) ||
                !r.read_bool(sq.camera_overridden) ||
                !r.read_bool(sq.camera_restored) ||
                !r.read_u32_le(sq.cues_fired_total) ||
                !r.read_u32_le(cam_count) ||
                cam_count > kMaxSaveSequenceCameras ||
                !r.has_at_least(cam_count, 57u)) {
                return fail("Corrupt sequence state section in save payload");
            }
            sq.camera_backups.resize(cam_count);
            for (uint32_t ci = 0u; ci < cam_count; ++ci) {
                SaveSequenceCameraBackup& cb = sq.camera_backups[ci];
                if (!r.read_string_le(cb.name) ||
                    !r.read_f3_le(cb.position) ||
                    !r.read_quat_le(cb.rotation) ||
                    !r.read_f3_le(cb.scale) ||
                    !r.read_f32_le(cb.fov_y_deg) ||
                    !r.read_f32_le(cb.near_z) ||
                    !r.read_f32_le(cb.far_z) ||
                    !r.read_bool(cb.primary)) {
                    return fail("Corrupt sequence camera backup entry in save payload");
                }
            }
            out.meta.active_sequence = std::move(sq);
        } else {
            r.pos = saved_pos;
        }
    }

    if (r.pos != payload.size()) {
        return fail("Trailing unread bytes at end of save payload");
    }
    return {};
}

// --- JSON encoding / decoding helpers ---

JsonValue f2_to_json(Float2 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(static_cast<double>(canonical_f32(v.x)));
    arr.push_back(static_cast<double>(canonical_f32(v.y)));
    return arr;
}

JsonValue f3_to_json(Float3 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(static_cast<double>(canonical_f32(v.x)));
    arr.push_back(static_cast<double>(canonical_f32(v.y)));
    arr.push_back(static_cast<double>(canonical_f32(v.z)));
    return arr;
}

JsonValue quat_to_json(Quat q) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(static_cast<double>(canonical_f32(q.x)));
    arr.push_back(static_cast<double>(canonical_f32(q.y)));
    arr.push_back(static_cast<double>(canonical_f32(q.z)));
    arr.push_back(static_cast<double>(canonical_f32(q.w)));
    return arr;
}

JsonValue u64_to_json(uint64_t v) {
    return JsonValue(std::to_string(v));
}

JsonValue i64_to_json(int64_t v) {
    return JsonValue(std::to_string(v));
}

std::string bytes_to_hex(std::span<const uint8_t> bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(bytes.size() * 2u);
    for (size_t idx = 0; idx < bytes.size(); ++idx) {
        out[idx * 2u] = kHex[(bytes[idx] >> 4u) & 0x0Fu];
        out[idx * 2u + 1u] = kHex[bytes[idx] & 0x0Fu];
    }
    return out;
}

bool hex_to_bytes(std::string_view hex, std::vector<uint8_t>& out, uint32_t max_bytes) {
    if ((hex.size() & 1u) != 0u) return false;
    const size_t n = hex.size() / 2u;
    if (n > max_bytes) return false;
    out.resize(n);
    auto nib = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t idx = 0; idx < n; ++idx) {
        const int hi = nib(hex[idx * 2u]);
        const int lo = nib(hex[idx * 2u + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[idx] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool json_to_bool(const JsonValue* v, bool& out) noexcept {
    if (!v || !v->is_bool()) return false;
    out = v->bool_val;
    return true;
}

bool json_to_f64(const JsonValue* v, double& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    out = canonical_f64(v->number_val);
    return true;
}

bool json_to_f32(const JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
    if (v->number_val < -max_f || v->number_val > max_f) {
        return false;
    }
    const float f = static_cast<float>(v->number_val);
    if (!std::isfinite(f)) return false;
    out = canonical_f32(f);
    return true;
}

bool json_to_u32(const JsonValue* v, uint32_t& out) noexcept {
    if (!v) return false;
    if (v->is_string()) {
        uint32_t parsed = 0;
        const char* first = v->string_val.data();
        const char* last = first + v->string_val.size();
        auto [ptr, ec] = std::from_chars(first, last, parsed);
        if (ec != std::errc{} || ptr != last) return false;
        out = parsed;
        return true;
    }
    if (!v->is_number() || !std::isfinite(v->number_val)) return false;
    const double r = std::round(v->number_val);
    if (r < 0.0 || std::abs(v->number_val - r) > 1e-6 ||
        r > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    out = static_cast<uint32_t>(r);
    return true;
}

bool json_to_u16(const JsonValue* v, uint16_t& out) noexcept {
    uint32_t tmp = 0;
    if (!json_to_u32(v, tmp) || tmp > std::numeric_limits<uint16_t>::max()) return false;
    out = static_cast<uint16_t>(tmp);
    return true;
}

bool json_to_i32(const JsonValue* v, int32_t& out) noexcept {
    if (!v) return false;
    if (v->is_string()) {
        int32_t parsed = 0;
        const char* first = v->string_val.data();
        const char* last = first + v->string_val.size();
        auto [ptr, ec] = std::from_chars(first, last, parsed);
        if (ec != std::errc{} || ptr != last) return false;
        out = parsed;
        return true;
    }
    if (!v->is_number() || !std::isfinite(v->number_val)) return false;
    const double r = std::round(v->number_val);
    if (std::abs(v->number_val - r) > 1e-6 ||
        r < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        r > static_cast<double>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(r);
    return true;
}

bool json_to_u64(const JsonValue* v, uint64_t& out) noexcept {
    if (!v) return false;
    if (v->is_string()) {
        const std::string_view sv = v->string_val;
        if (sv.empty()) return false;
        uint64_t parsed = 0;
        int base = 10;
        std::string_view digits = sv;
        if (digits.starts_with("0x") || digits.starts_with("0X")) {
            base = 16;
            digits.remove_prefix(2);
        }
        if (digits.empty()) return false;
        const char* first = digits.data();
        const char* last = first + digits.size();
        auto [ptr, ec] = std::from_chars(first, last, parsed, base);
        if (ec != std::errc{} || ptr != last) return false;
        out = parsed;
        return true;
    }
    if (v->is_number() && std::isfinite(v->number_val)) {
        const double r = std::round(v->number_val);
        // Reject numbers beyond exact IEEE 754 double integer range
        if (r < 0.0 || std::abs(v->number_val - r) > 1e-6 || r > 9007199254740992.0) {
            return false;
        }
        out = static_cast<uint64_t>(r);
        return true;
    }
    return false;
}

bool json_to_i64(const JsonValue* v, int64_t& out) noexcept {
    if (!v) return false;
    if (v->is_string()) {
        const std::string_view sv = v->string_val;
        if (sv.empty()) return false;
        int64_t parsed = 0;
        const char* first = sv.data();
        const char* last = first + sv.size();
        auto [ptr, ec] = std::from_chars(first, last, parsed, 10);
        if (ec != std::errc{} || ptr != last) return false;
        out = parsed;
        return true;
    }
    if (v->is_number() && std::isfinite(v->number_val)) {
        const double r = std::round(v->number_val);
        if (std::abs(v->number_val - r) > 1e-6 ||
            r < -9007199254740992.0 || r > 9007199254740992.0) {
            return false;
        }
        out = static_cast<int64_t>(r);
        return true;
    }
    return false;
}

bool json_to_str(const JsonValue* v, std::string& out, uint32_t max_len = kMaxSaveStringBytes) {
    if (!v || !v->is_string() || v->string_val.size() > max_len) return false;
    out = v->string_val;
    return true;
}

bool json_to_f2(const JsonValue* v, Float2& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 2u) return false;
    return json_to_f32(&v->array_val[0], out.x) && json_to_f32(&v->array_val[1], out.y);
}

bool json_to_f3(const JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    return json_to_f32(&v->array_val[0], out.x) &&
           json_to_f32(&v->array_val[1], out.y) &&
           json_to_f32(&v->array_val[2], out.z);
}

bool json_to_quat(const JsonValue* v, Quat& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 4u) return false;
    return json_to_f32(&v->array_val[0], out.x) &&
           json_to_f32(&v->array_val[1], out.y) &&
           json_to_f32(&v->array_val[2], out.z) &&
           json_to_f32(&v->array_val[3], out.w);
}

bool json_to_entity_id(const JsonValue* v, EntityId& out, bool allow_empty = false) {
    if (!v || !v->is_string()) return false;
    if (allow_empty && v->string_val.empty()) {
        out = EntityId{};
        return true;
    }
    auto parsed = EntityId::parse(v->string_val);
    if (!parsed) return false;
    out = *parsed;
    return true;
}

std::string_view body_type_to_str(ecs::BodyType t) noexcept {
    switch (t) {
        case ecs::BodyType::Static:    return "static";
        case ecs::BodyType::Dynamic:   return "dynamic";
        case ecs::BodyType::Kinematic: return "kinematic";
    }
    return "dynamic";
}

bool str_to_body_type(std::string_view s, ecs::BodyType& out) noexcept {
    if (s == "static")    { out = ecs::BodyType::Static;    return true; }
    if (s == "dynamic")   { out = ecs::BodyType::Dynamic;   return true; }
    if (s == "kinematic") { out = ecs::BodyType::Kinematic; return true; }
    return false;
}

std::string_view shape_type_to_str(ecs::ShapeType s) noexcept {
    switch (s) {
        case ecs::ShapeType::Sphere:      return "sphere";
        case ecs::ShapeType::Box:         return "box";
        case ecs::ShapeType::Capsule:     return "capsule";
        case ecs::ShapeType::Plane:       return "plane";
        case ecs::ShapeType::Heightfield: return "heightfield";
    }
    return "box";
}

bool str_to_shape_type(std::string_view s, ecs::ShapeType& out) noexcept {
    if (s == "sphere")      { out = ecs::ShapeType::Sphere;      return true; }
    if (s == "box")         { out = ecs::ShapeType::Box;         return true; }
    if (s == "capsule")     { out = ecs::ShapeType::Capsule;     return true; }
    if (s == "plane")       { out = ecs::ShapeType::Plane;       return true; }
    if (s == "heightfield") { out = ecs::ShapeType::Heightfield; return true; }
    return false;
}

bool is_non_saveable_auxiliary_entity(const ecs::World& world, ecs::Entity e) noexcept {
    if (world.has<ecs::PersistentIdComponent>(e)) {
        const auto* pid = world.get<ecs::PersistentIdComponent>(e);
        if (pid && pid->is_valid()) {
            return false;
        }
    }
    if (world.has<ecs::CameraComponent>(e) ||
        world.has<ecs::DirectionalLightComponent>(e) ||
        world.has<ecs::PointLightComponent>(e) ||
        world.has<ecs::SpotLightComponent>(e) ||
        world.has<ecs::AreaLightComponent>(e) ||
        world.has<ecs::EnvironmentComponent>(e) ||
        world.has<ecs::AtmosphereComponent>(e) ||
        world.has<ecs::VolumetricCloudComponent>(e)) {
        return true;
    }
    if (const auto* nc = world.get<ecs::NameComponent>(e)) {
        if (nc->view().starts_with("__HLOD_")) {
            return true;
        }
    }
    return false;
}

EntityId resolve_entity_persistent_id(const ecs::World& world,
                                      ecs::Entity e,
                                      bool& out_had_explicit_pid) noexcept {
    if (const auto* pid = world.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
        out_had_explicit_pid = true;
        return EntityId{pid->hi, pid->lo};
    }
    out_had_explicit_pid = false;
    if (const auto* nc = world.get<ecs::NameComponent>(e); nc && !nc->view().empty()) {
        return EntityId::from_path("stratum.save.dynamic", nc->view());
    }
    return EntityId::from_seed(
        fnv1a_64("stratum.save.anon"),
        e.packed() ^ 0x9E3779B97F4A7C15ULL);
}

uint64_t current_unix_timestamp() noexcept {
    const auto now = std::chrono::system_clock::now();
    const auto secs = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
    return (secs > 0) ? static_cast<uint64_t>(secs) : 0ULL;
}

Status write_bytes_atomic_file(const std::filesystem::path& dst,
                               std::span<const uint8_t> bytes) {
    if (dst.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty save file path"));
    }
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create save directory '" + dst.parent_path().string() + "': " + ec.message()));
        }
    }

    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp = dst;
    tmp += ".tmp." + std::to_string(core::os_pid()) + "." +
           std::to_string(tmp_seq.fetch_add(1u, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed to open temp save file: " + tmp.string()));
        }
        if (!bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed writing temp save file: " + tmp.string()));
        }
    }

    Status rep = core::os_atomic_replace_file(tmp, dst);
    if (!rep) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return rep;
    }
    return {};
}

Status refresh_header_integrity(SaveGameData& data) {
    SceneVector<uint8_t> payload;
    if (auto st = encode_payload(data, payload); !st) {
        return st;
    }
    std::memcpy(data.header.magic, kSaveMagic, 4u);
    data.header.payload_bytes = static_cast<uint64_t>(payload.size());
    data.header.checksum_fnv1a64 = compute_save_checksum(
        data.header, std::span<const uint8_t>(payload.data(), payload.size()));
    return {};
}

} // namespace

// --- SaveCustomBag ---

void SaveCustomBag::set_bool(std::string key, bool value) {
    entries_.insert_or_assign(std::move(key), SaveCustomValue{value});
}

void SaveCustomBag::set_int(std::string key, int64_t value) {
    entries_.insert_or_assign(std::move(key), SaveCustomValue{value});
}

void SaveCustomBag::set_double(std::string key, double value) {
    entries_.insert_or_assign(std::move(key), SaveCustomValue{value});
}

void SaveCustomBag::set_string(std::string key, std::string value) {
    entries_.insert_or_assign(std::move(key), SaveCustomValue{std::move(value)});
}

void SaveCustomBag::set_vec3(std::string key, Vec3 value) {
    entries_.insert_or_assign(std::move(key), SaveCustomValue{value});
}

void SaveCustomBag::set(std::string key, SaveCustomValue value) {
    entries_.insert_or_assign(std::move(key), std::move(value));
}

const SaveCustomValue* SaveCustomBag::find(std::string_view key) const noexcept {
    auto it = entries_.find(key);
    return (it != entries_.end()) ? &it->second : nullptr;
}

std::optional<bool> SaveCustomBag::get_bool(std::string_view key) const noexcept {
    const SaveCustomValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* b = std::get_if<bool>(v)) return *b;
    return std::nullopt;
}

std::optional<int64_t> SaveCustomBag::get_int(std::string_view key) const noexcept {
    const SaveCustomValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* iv = std::get_if<int64_t>(v)) return *iv;
    return std::nullopt;
}

std::optional<double> SaveCustomBag::get_double(std::string_view key) const noexcept {
    const SaveCustomValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* dv = std::get_if<double>(v)) return *dv;
    return std::nullopt;
}

std::optional<std::string_view> SaveCustomBag::get_string(std::string_view key) const noexcept {
    const SaveCustomValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* sv = std::get_if<std::string>(v)) return std::string_view(*sv);
    return std::nullopt;
}

std::optional<Vec3> SaveCustomBag::get_vec3(std::string_view key) const noexcept {
    const SaveCustomValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* vv = std::get_if<Vec3>(v)) return *vv;
    return std::nullopt;
}

bool SaveCustomBag::contains(std::string_view key) const noexcept {
    return entries_.find(key) != entries_.end();
}

bool SaveCustomBag::erase(std::string_view key) {
    auto it = entries_.find(key);
    if (it == entries_.end()) return false;
    entries_.erase(it);
    return true;
}

// --- SaveMigrationRegistry ---

Status SaveMigrationRegistry::register_migrator(uint32_t from_ver, uint32_t to_ver, SaveMigratorFn fn) {
    if (from_ver < kMinSaveVersion || to_ver <= from_ver || !fn) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Invalid save migrator registration (requires from_ver >= 1, to_ver > from_ver, valid fn)"));
    }
    migrators_[from_ver] = Entry{to_ver, std::move(fn)};
    if (to_ver > target_version_) {
        target_version_ = to_ver;
    }
    return {};
}

Result<SaveMigrationReport> SaveMigrationRegistry::migrate(SaveGameData& data) const {
    const uint32_t start_ver = data.header.version;
    if (start_ver == 0u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Save version 0 is invalid"));
    }
    if (start_ver > target_version_) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Save version {} is newer than supported version {}", start_ver, target_version_)));
    }

    SaveMigrationReport report{};
    report.from_version = start_ver;
    report.to_version = target_version_;
    report.steps_applied = 0u;
    report.migrated = false;

    uint32_t cur_ver = start_ver;
    constexpr uint32_t kMaxMigrationSteps = 1024u;
    while (cur_ver < target_version_) {
        if (report.steps_applied >= kMaxMigrationSteps) {
            return std::unexpected(make_error(ErrorCode::Internal, "Save migration exceeded step limit"));
        }
        auto it = migrators_.find(cur_ver);
        if (it == migrators_.end() || it->second.to_version <= cur_ver ||
            it->second.to_version > target_version_) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                std::format("No save migrator registered from version {} toward {}", cur_ver, target_version_)));
        }
        if (auto st = it->second.fn(data); !st) {
            return std::unexpected(st.error());
        }
        cur_ver = it->second.to_version;
        data.header.version = cur_ver;
        ++report.steps_applied;
        report.migrated = true;
    }

    report.to_version = cur_ver;
    return report;
}

// --- Validation & Checksum ---

uint64_t compute_save_checksum(const SaveHeader& header,
                               std::span<const uint8_t> payload) noexcept {
    uint8_t meta_bytes[32]{};
    std::memcpy(meta_bytes, header.magic, 4u);
    auto put_u32 = [](uint8_t* dst, uint32_t v) noexcept {
        dst[0] = static_cast<uint8_t>(v & 0xFFu);
        dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };
    auto put_u64 = [](uint8_t* dst, uint64_t v) noexcept {
        for (size_t idx = 0; idx < 8u; ++idx) {
            dst[idx] = static_cast<uint8_t>((v >> (idx * 8u)) & 0xFFu);
        }
    };
    put_u32(meta_bytes + 4, header.version);
    put_u64(meta_bytes + 8, header.scene_hash);
    put_u64(meta_bytes + 16, header.payload_bytes);
    put_u64(meta_bytes + 24, header.timestamp_unix);

    uint64_t h = hash_bytes(meta_bytes, sizeof(meta_bytes), kFnv1a64OffsetBasis);
    if (!payload.empty()) {
        h = hash_bytes(payload.data(), payload.size(), h);
    }
    return h;
}

Status validate_save_data(const SaveGameData& data) {
    auto fail = [](std::string msg) -> Status {
        return std::unexpected(make_error(ErrorCode::ParseError, std::move(msg)));
    };

    if (std::memcmp(data.header.magic, kSaveMagic, 4u) != 0) {
        return fail("Invalid SaveHeader magic");
    }
    if (data.header.version == 0u) {
        return fail("Invalid SaveHeader version 0");
    }
    if (data.meta.scene_uri.size() > kMaxSaveStringBytes) {
        return fail("scene_uri exceeds maximum length");
    }
    if (!is_finite_d(data.meta.sim_time) || data.meta.sim_time < 0.0) {
        return fail("Invalid sim_time in save metadata");
    }
    if (!is_finite_d(data.meta.fixed_dt) ||
        data.meta.fixed_dt < kMinValidFixedDt ||
        data.meta.fixed_dt > kMaxValidFixedDt) {
        return fail("Invalid fixed_dt in save metadata");
    }
    if (!is_finite_f(data.meta.time_scale) ||
        data.meta.time_scale < 0.0f ||
        data.meta.time_scale > kMaxValidTimeScale) {
        return fail("Invalid time_scale in save metadata");
    }
    if (!is_finite_d(data.meta.clock_accumulator) ||
        data.meta.clock_accumulator < 0.0 ||
        data.meta.clock_accumulator > 64.0) {
        return fail("Invalid clock_accumulator in save metadata");
    }
    if (!is_finite_f3(data.meta.gravity) ||
        std::abs(data.meta.gravity.x) > 1e4f ||
        std::abs(data.meta.gravity.y) > 1e4f ||
        std::abs(data.meta.gravity.z) > 1e4f) {
        return fail("Invalid gravity in save metadata");
    }
    if (!is_finite_f3(data.meta.streaming_source_pos)) {
        return fail("Invalid streaming_source_pos in save metadata");
    }
    if (data.meta.loaded_stream_cells.size() > kMaxSaveStreamCells) {
        return fail("loaded_stream_cells exceeds maximum limit");
    }
    if (data.meta.active_sequence) {
        const SaveSequenceState& sq = *data.meta.active_sequence;
        if (sq.sequence_uri.size() > kMaxSaveStringBytes ||
            sq.sequence_name.size() > kMaxSaveStringBytes) {
            return fail("Sequence string exceeds maximum length in save metadata");
        }
        if (!is_finite_f(sq.time_sec) || sq.time_sec < 0.0f || sq.time_sec > 86400.0f) {
            return fail("Invalid sequence time_sec in save metadata");
        }
        if (!is_finite_f(sq.playback_rate) || sq.playback_rate < 0.0f || sq.playback_rate > 16.0f) {
            return fail("Invalid sequence playback_rate in save metadata");
        }
        if (sq.camera_backups.size() > kMaxSaveSequenceCameras) {
            return fail("Sequence camera_backups exceeds maximum limit");
        }
        for (const SaveSequenceCameraBackup& cb : sq.camera_backups) {
            if (cb.name.size() > kMaxSaveStringBytes ||
                !is_finite_f3(cb.position) ||
                !is_valid_quat(cb.rotation) ||
                !is_finite_f3(cb.scale) ||
                !is_finite_f(cb.fov_y_deg) || cb.fov_y_deg < 1.0f || cb.fov_y_deg > 179.0f ||
                !is_finite_f(cb.near_z) || cb.near_z <= 0.0f ||
                !is_finite_f(cb.far_z) || cb.far_z <= cb.near_z) {
                return fail("Invalid sequence camera backup in save metadata");
            }
        }
    }

    if (data.custom_bag.size() > kMaxSaveCustomEntries) {
        return fail("SaveCustomBag exceeds maximum entry limit");
    }
    for (const auto& [k, val] : data.custom_bag.entries()) {
        if (k.size() > kMaxSaveStringBytes) {
            return fail("SaveCustomBag key exceeds maximum length");
        }
        if (const auto* dv = std::get_if<double>(&val)) {
            if (!is_finite_d(*dv)) {
                return fail("Non-finite double in SaveCustomBag key '" + k + "'");
            }
        } else if (const auto* sv = std::get_if<std::string>(&val)) {
            if (sv->size() > kMaxSaveStringBytes) {
                return fail("String value in SaveCustomBag exceeds maximum length");
            }
        } else if (const auto* vv = std::get_if<Vec3>(&val)) {
            if (!is_finite_v3(*vv)) {
                return fail("Non-finite Vec3 in SaveCustomBag key '" + k + "'");
            }
        }
    }

    if (data.entities.size() > kMaxSaveEntities) {
        return fail("Entity snapshot count exceeds maximum limit");
    }
    if (data.despawned_entities.size() > kMaxSaveEntities) {
        return fail("Despawned entity count exceeds maximum limit");
    }

    std::unordered_set<EntityId> seen_entities;
    seen_entities.reserve(data.entities.size());
    for (const SaveEntitySnapshot& ent : data.entities) {
        if (!ent.id.is_valid()) {
            return fail("SaveEntitySnapshot has null EntityId");
        }
        if (!seen_entities.insert(ent.id).second) {
            return fail("Duplicate EntityId in save entities: " + ent.id.to_string());
        }
        if (ent.name.size() > kMaxSaveStringBytes) {
            return fail("Entity name exceeds maximum length");
        }
        if (ent.parent_id == ent.id) {
            return fail("Self-parented entity in save snapshot");
        }

        if (ent.transform) {
            const auto& tf = *ent.transform;
            if (!is_finite_f3(tf.position) ||
                std::abs(tf.position.x) > kMaxValidCoordAbs ||
                std::abs(tf.position.y) > kMaxValidCoordAbs ||
                std::abs(tf.position.z) > kMaxValidCoordAbs) {
                return fail("Invalid Transform position in save entity '" + ent.name + "'");
            }
            if (!is_valid_quat(tf.rotation)) {
                return fail("Invalid Transform rotation quaternion in save entity '" + ent.name + "'");
            }
            if (!is_finite_f3(tf.scale) ||
                std::abs(tf.scale.x) > kMaxValidScaleAbs ||
                std::abs(tf.scale.y) > kMaxValidScaleAbs ||
                std::abs(tf.scale.z) > kMaxValidScaleAbs) {
                return fail("Invalid Transform scale in save entity '" + ent.name + "'");
            }
        }
        if (ent.rigid_body) {
            const auto& rb = *ent.rigid_body;
            if (static_cast<uint8_t>(rb.type) > static_cast<uint8_t>(ecs::BodyType::Kinematic)) {
                return fail("Invalid RigidBody BodyType");
            }
            if (!is_finite_f(rb.mass) || rb.mass < 0.0f ||
                !is_finite_f(rb.restitution) || rb.restitution < 0.0f || rb.restitution > 1.0f ||
                !is_finite_f(rb.friction) || rb.friction < 0.0f ||
                !is_finite_f(rb.linear_damping) || rb.linear_damping < 0.0f ||
                !is_finite_f(rb.angular_damping) || rb.angular_damping < 0.0f ||
                !is_finite_f3(rb.linear_velocity) ||
                !is_finite_f3(rb.angular_velocity) ||
                !is_finite_f(rb.sleep_timer) || rb.sleep_timer < 0.0f) {
                return fail("Invalid RigidBody numeric field in save entity '" + ent.name + "'");
            }
        }
        if (ent.collider) {
            const auto& col = *ent.collider;
            if (static_cast<uint8_t>(col.shape) > static_cast<uint8_t>(ecs::ShapeType::Heightfield)) {
                return fail("Invalid Collider ShapeType");
            }
            if (!is_finite_f3(col.half_extents) ||
                col.half_extents.x < 0.0f || col.half_extents.y < 0.0f || col.half_extents.z < 0.0f ||
                !is_finite_f(col.radius) || col.radius < 0.0f ||
                !is_finite_f(col.half_height) || col.half_height < 0.0f ||
                !is_finite_f3(col.plane_normal) || !is_finite_f(col.plane_offset)) {
                return fail("Invalid Collider numeric field");
            }
        }
        if (ent.character_controller) {
            const auto& cc = *ent.character_controller;
            if (!is_finite_f(cc.radius) || cc.radius <= 0.0f ||
                !is_finite_f(cc.half_height) || cc.half_height < 0.0f ||
                !is_finite_f(cc.max_slope_deg) || cc.max_slope_deg < 0.0f || cc.max_slope_deg > 89.9f ||
                !is_finite_f(cc.step_height) || cc.step_height < 0.0f ||
                !is_finite_f(cc.skin_width) || cc.skin_width < 0.0f ||
                !is_finite_f3(cc.velocity) || !is_finite_f3(cc.ground_normal)) {
                return fail("Invalid CharacterController field");
            }
        }
        if (ent.skinned_mesh) {
            const auto& sk = *ent.skinned_mesh;
            if (!is_finite_f(sk.time_sec) || !is_finite_f(sk.speed)) {
                return fail("Invalid SkinnedMesh timing field");
            }
            if (sk.layers.size() > kMaxSaveAnimLayers) {
                return fail("SkinnedMesh animation layers exceed limit");
            }
            for (const SaveAnimLayerState& lyr : sk.layers) {
                if (!is_finite_f(lyr.time_sec) || !is_finite_f(lyr.speed) ||
                    !is_finite_f(lyr.weight) || lyr.weight < 0.0f || lyr.weight > 1.0f ||
                    !is_finite_f(lyr.param_1d) || !is_finite_f2(lyr.param_2d) ||
                    !is_finite_f(lyr.blend_phase)) {
                    return fail("Invalid AnimLayer field");
                }
            }
        }
        if (ent.audio_source) {
            const auto& au = *ent.audio_source;
            if (!is_finite_f(au.volume) || au.volume < 0.0f ||
                !is_finite_f(au.pitch) || au.pitch <= 0.0f ||
                !is_finite_f(au.min_distance) || au.min_distance < 0.0f ||
                !is_finite_f(au.max_distance) || au.max_distance < au.min_distance) {
                return fail("Invalid AudioSource field");
            }
        }
        if (ent.particle_emitter) {
            const auto& pe = *ent.particle_emitter;
            if (pe.max_particles > 1000000u ||
                !is_finite_f(pe.spawn_rate) || pe.spawn_rate < 0.0f ||
                !is_finite_f(pe.burst_interval) || pe.burst_interval < 0.0f) {
                return fail("Invalid ParticleEmitter field");
            }
        }
        if (ent.nav_agent) {
            const auto& na = *ent.nav_agent;
            if (!is_finite_f(na.radius) || na.radius <= 0.0f ||
                !is_finite_f(na.height) || na.height <= 0.0f ||
                !is_finite_f(na.max_speed) || na.max_speed < 0.0f ||
                !is_finite_f(na.max_acceleration) || na.max_acceleration < 0.0f ||
                !is_finite_f3(na.target)) {
                return fail("Invalid NavAgent field");
            }
        }
        if (ent.script) {
            const auto& sc = *ent.script;
            if (sc.script_uri.size() > kMaxSaveStringBytes ||
                sc.vm_vars.size() > kMaxSaveVmVars ||
                sc.vm_registers.size() > kMaxSaveVmRegs ||
                sc.native_state.size() > kMaxSaveBlobBytes) {
                return fail("Script state exceeds bounds");
            }
            for (const SaveScriptVmVar& sv : sc.vm_vars) {
                if (sv.reg_idx >= kMaxSaveVmRegs || !is_finite_f(sv.value)) {
                    return fail("Invalid Script VM variable");
                }
            }
            for (float rv : sc.vm_registers) {
                if (!is_finite_f(rv)) {
                    return fail("Non-finite Script VM register");
                }
            }
        }
        if (ent.ai_agent) {
            const auto& ai = *ent.ai_agent;
            if (!is_finite_f(ai.sight_range) || ai.sight_range < 0.0f ||
                !is_finite_f(ai.fov_deg) || ai.fov_deg <= 0.0f || ai.fov_deg > 360.0f ||
                !is_finite_f(ai.eye_height) ||
                !is_finite_f(ai.hearing_range) || ai.hearing_range < 0.0f ||
                !is_finite_f(ai.hearing_threshold) || ai.hearing_threshold < 0.0f ||
                !is_finite_f(ai.memory_duration_sec) || ai.memory_duration_sec < 0.0f ||
                !is_finite_f3(ai.patrol_a) || !is_finite_f3(ai.patrol_b) ||
                ai.blackboard.size() > kMaxSaveBlackboardEntries ||
                ai.bt_memory.size() > kMaxSaveBtMemory ||
                ai.memories.size() > kMaxSaveAiMemories) {
                return fail("Invalid AiAgent field or bounds exceeded");
            }
            for (const SaveBlackboardEntry& be : ai.blackboard) {
                if (be.key.empty() || be.key.size() > kMaxSaveStringBytes ||
                    be.value_type > 6u || be.string_val.size() > kMaxSaveStringBytes ||
                    !is_finite_f(be.float_val) || !is_finite_f3(be.vec3_val)) {
                    return fail("Invalid Blackboard entry in AiAgent");
                }
            }
            for (const SaveBtNodeMemory& bm : ai.bt_memory) {
                if (!is_finite_f(bm.elapsed_sec) || bm.elapsed_sec < 0.0f ||
                    !is_finite_f(bm.cooldown_remaining) || bm.cooldown_remaining < 0.0f ||
                    bm.last_status > 2u) {
                    return fail("Invalid BT node memory in AiAgent");
                }
            }
            for (const SavePerceivedStimulus& pm : ai.memories) {
                if (!is_finite_f3(pm.last_known_pos) || pm.kind > 1u ||
                    !is_finite_f(pm.strength) || pm.strength < 0.0f ||
                    !is_finite_f(pm.threat_multiplier) || pm.threat_multiplier < 0.0f ||
                    !is_finite_f(pm.threat_score) || pm.threat_score < 0.0f ||
                    !is_finite_f(pm.age_sec) || pm.age_sec < 0.0f) {
                    return fail("Invalid perception memory in AiAgent");
                }
            }
        }
        if (ent.cloth) {
            const auto& cl = *ent.cloth;
            if (cl.cols < 2u || cl.rows < 2u || cl.pin_mode > 4u ||
                !is_finite_f(cl.width) || cl.width <= 0.0f ||
                !is_finite_f(cl.height) || cl.height <= 0.0f ||
                !is_finite_f(cl.bottom_width) || cl.bottom_width <= 0.0f ||
                !is_finite_f(cl.sim_time) || cl.sim_time < 0.0f ||
                cl.positions.size() > kMaxSaveClothVerts ||
                cl.prev_positions.size() != cl.positions.size() ||
                cl.velocities.size() != cl.positions.size() ||
                cl.inv_masses.size() != cl.positions.size() ||
                cl.stretch_active.size() > kMaxSaveClothConstraints ||
                cl.bend_active.size() > kMaxSaveClothConstraints ||
                cl.tri_torn.size() > kMaxSaveClothConstraints ||
                cl.bone_pins.size() > kMaxSaveClothVerts) {
                return fail("Invalid Cloth state in save data");
            }
            for (size_t i = 0u; i < cl.positions.size(); ++i) {
                if (!is_finite_f3(cl.positions[i]) || !is_finite_f3(cl.prev_positions[i]) ||
                    !is_finite_f3(cl.velocities[i]) || !is_finite_f(cl.inv_masses[i]) || cl.inv_masses[i] < 0.0f) {
                    return fail("Non-finite Cloth particle in save data");
                }
            }
            for (const SaveClothBonePin& bp : cl.bone_pins) {
                if (!is_finite_f3(bp.local_offset) ||
                    (!cl.positions.empty() && bp.vertex_index >= cl.positions.size())) {
                    return fail("Invalid Cloth bone_pin in save data");
                }
            }
        }
        if (ent.hair) {
            const auto& hr = *ent.hair;
            if (hr.guide_strand_count == 0u || hr.points_per_strand < 3u ||
                !is_finite_f(hr.strand_length) || hr.strand_length <= 0.0f ||
                !is_finite_f(hr.sim_time) || hr.sim_time < 0.0f ||
                hr.positions.size() > kMaxSaveHairPoints ||
                hr.prev_positions.size() != hr.positions.size() ||
                hr.prev_frame_positions.size() != hr.positions.size() ||
                hr.velocities.size() != hr.positions.size()) {
                return fail("Invalid Hair state in save data");
            }
            for (size_t i = 0u; i < hr.positions.size(); ++i) {
                if (!is_finite_f3(hr.positions[i]) || !is_finite_f3(hr.prev_positions[i]) ||
                    !is_finite_f3(hr.prev_frame_positions[i]) || !is_finite_f3(hr.velocities[i])) {
                    return fail("Non-finite Hair point in save data");
                }
            }
        }
    }

    for (const EntityId& did : data.despawned_entities) {
        if (!did.is_valid()) {
            return fail("Null EntityId in despawned_entities");
        }
        if (seen_entities.contains(did)) {
            return fail("EntityId appears in both live entities and despawned_entities: " + did.to_string());
        }
    }

    // Detect multi-node parent hierarchy cycles (e.g. A -> B -> A) before mutating any live world.
    {
        std::unordered_map<EntityId, EntityId> parent_of;
        parent_of.reserve(data.entities.size());
        for (const SaveEntitySnapshot& ent : data.entities) {
            if (ent.parent_id.is_valid()) {
                parent_of.emplace(ent.id, ent.parent_id);
            }
        }
        std::unordered_map<EntityId, uint8_t> visit_state;
        visit_state.reserve(parent_of.size());
        for (const auto& [start_id, _] : parent_of) {
            if (visit_state[start_id] != 0u) continue;
            std::vector<EntityId> chain;
            EntityId cur = start_id;
            while (cur.is_valid()) {
                auto pit = parent_of.find(cur);
                if (pit == parent_of.end()) break;
                const uint8_t st = visit_state[cur];
                if (st == 1u) {
                    return fail("Parent hierarchy cycle detected in save entities");
                }
                if (st == 2u) {
                    break;
                }
                visit_state[cur] = 1u;
                chain.push_back(cur);
                cur = pit->second;
            }
            for (const EntityId& cid : chain) {
                visit_state[cid] = 2u;
            }
        }
    }

    if (data.physics_manifolds.size() > kMaxSavePhysicsManifolds) {
        return fail("Physics manifold count exceeds limit");
    }
    for (const SavePhysicsManifold& m : data.physics_manifolds) {
        if (!m.entity_a.is_valid() || !m.entity_b.is_valid() ||
            !is_finite_f3(m.normal) || !is_finite_f3(m.t1) || !is_finite_f3(m.t2) ||
            m.point_count > 4u) {
            return fail("Invalid PhysicsManifold in save data");
        }
        for (uint32_t pi = 0; pi < m.point_count; ++pi) {
            const auto& pt = m.points[pi];
            if (!is_finite_f3(pt.position) ||
                !is_finite_f(pt.normal_impulse) ||
                !is_finite_f(pt.tangent_impulse_0) ||
                !is_finite_f(pt.tangent_impulse_1)) {
                return fail("Non-finite PhysicsContactPoint in save data");
            }
        }
    }

    return {};
}

// --- Binary Codec ---

Result<std::vector<uint8_t>> serialize_save_binary(const SaveGameData& data,
                                                   SaveHeader* out_final_header) {
    if (auto vst = validate_save_data(data); !vst) {
        return std::unexpected(vst.error());
    }

    SceneVector<uint8_t> payload;
    if (auto est = encode_payload(data, payload); !est) {
        return std::unexpected(est.error());
    }

    SaveHeader hdr = data.header;
    std::memcpy(hdr.magic, kSaveMagic, 4u);
    if (hdr.version == 0u) {
        hdr.version = kCurrentSaveVersion;
    }
    hdr.payload_bytes = static_cast<uint64_t>(payload.size());
    hdr.checksum_fnv1a64 = compute_save_checksum(
        hdr, std::span<const uint8_t>(payload.data(), payload.size()));

    SceneVector<uint8_t> full;
    full.reserve(kSaveHeaderBytes + payload.size());
    for (char c : hdr.magic) {
        write_u8(full, static_cast<uint8_t>(c));
    }
    write_u32_le(full, hdr.version);
    write_u64_le(full, hdr.scene_hash);
    write_u64_le(full, hdr.payload_bytes);
    write_u64_le(full, hdr.checksum_fnv1a64);
    write_u64_le(full, hdr.timestamp_unix);
    full.insert(full.end(), payload.begin(), payload.end());

    if (out_final_header) {
        *out_final_header = hdr;
    }

    std::vector<uint8_t> result(full.begin(), full.end());
    return result;
}

Result<SaveGameData> deserialize_save_binary(std::span<const uint8_t> bytes,
                                             const SaveMigrationRegistry* migrators) {
    if (bytes.size() < kSaveHeaderBytes) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Save binary buffer smaller than 40-byte SaveHeader"));
    }

    ByteReader hr{bytes.data(), kSaveHeaderBytes, 0u};
    SaveHeader hdr{};
    if (!hr.read_bytes(hdr.magic, 4u) ||
        std::memcmp(hdr.magic, kSaveMagic, 4u) != 0) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Invalid save file magic (expected 'STSV')"));
    }
    if (!hr.read_u32_le(hdr.version) ||
        !hr.read_u64_le(hdr.scene_hash) ||
        !hr.read_u64_le(hdr.payload_bytes) ||
        !hr.read_u64_le(hdr.checksum_fnv1a64) ||
        !hr.read_u64_le(hdr.timestamp_unix)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated SaveHeader"));
    }

    if (hdr.version == 0u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid save version 0"));
    }
    const uint32_t max_ver = migrators ? migrators->target_version() : kCurrentSaveVersion;
    if (hdr.version > max_ver) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported future save version {} (max supported {})", hdr.version, max_ver)));
    }

    if (hdr.payload_bytes > kMaxSavePayloadBytes) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Save payload_bytes exceeds maximum allowed size"));
    }
    uint64_t expected_total = 0;
    if (!core::checked_add<uint64_t>(kSaveHeaderBytes, hdr.payload_bytes, expected_total) ||
        expected_total != static_cast<uint64_t>(bytes.size())) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Save file length mismatch (truncated or trailing bytes)"));
    }

    const std::span<const uint8_t> payload_span = bytes.subspan(kSaveHeaderBytes);
    const uint64_t actual_checksum = compute_save_checksum(hdr, payload_span);
    if (actual_checksum != hdr.checksum_fnv1a64) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Save file FNV-1a checksum verification failed (corrupted data)"));
    }

    SaveGameData out{};
    out.header = hdr;
    if (auto dst = decode_payload(payload_span, out); !dst) {
        return std::unexpected(dst.error());
    }
    if (auto vst = validate_save_data(out); !vst) {
        return std::unexpected(vst.error());
    }

    if (migrators != nullptr && out.header.version < migrators->target_version()) {
        auto mres = migrators->migrate(out);
        if (!mres) {
            return std::unexpected(mres.error());
        }
        if (auto vst = validate_save_data(out); !vst) {
            return std::unexpected(vst.error());
        }
        if (auto rst = refresh_header_integrity(out); !rst) {
            return std::unexpected(rst.error());
        }
    }

    return out;
}

// --- JSON Codec ---

Result<std::string> serialize_save_json(const SaveGameData& input,
                                        int indent,
                                        SaveHeader* out_final_header) {
    if (auto vst = validate_save_data(input); !vst) {
        return std::unexpected(vst.error());
    }

    SaveGameData data = input;
    canonicalize_save_copy(data);

    SceneVector<uint8_t> canonical_payload;
    if (auto est = encode_payload(data, canonical_payload); !est) {
        return std::unexpected(est.error());
    }

    SaveHeader hdr = data.header;
    std::memcpy(hdr.magic, kSaveMagic, 4u);
    if (hdr.version == 0u) {
        hdr.version = kCurrentSaveVersion;
    }
    hdr.payload_bytes = static_cast<uint64_t>(canonical_payload.size());
    hdr.checksum_fnv1a64 = compute_save_checksum(
        hdr, std::span<const uint8_t>(canonical_payload.data(), canonical_payload.size()));

    JsonValue root = JsonValue::make_object();
    root.set("magic", std::string(hdr.magic, 4u));
    root.set("version", hdr.version);
    root.set("scene_hash", u64_to_json(hdr.scene_hash));
    root.set("payload_bytes", u64_to_json(hdr.payload_bytes));
    root.set("checksum_fnv1a64", u64_to_json(hdr.checksum_fnv1a64));
    root.set("timestamp_unix", u64_to_json(hdr.timestamp_unix));

    // Meta
    JsonValue jmeta = JsonValue::make_object();
    jmeta.set("scene_uri", data.meta.scene_uri);
    jmeta.set("scene_schema_version", data.meta.scene_schema_version);
    jmeta.set("sim_time", canonical_f64(data.meta.sim_time));
    jmeta.set("fixed_tick", u64_to_json(data.meta.fixed_tick));
    jmeta.set("fixed_dt", canonical_f64(data.meta.fixed_dt));
    jmeta.set("time_scale", static_cast<double>(canonical_f32(data.meta.time_scale)));
    jmeta.set("clock_accumulator", canonical_f64(data.meta.clock_accumulator));
    jmeta.set("render_frame", u64_to_json(data.meta.render_frame));
    jmeta.set("paused", data.meta.paused);
    jmeta.set("rng_seed", u64_to_json(data.meta.rng_seed));
    jmeta.set("gravity", f3_to_json(data.meta.gravity));
    jmeta.set("has_streaming_source", data.meta.has_streaming_source);
    jmeta.set("streaming_source_pos", f3_to_json(data.meta.streaming_source_pos));
    JsonValue jcells = JsonValue::make_array();
    for (const GridCoord& gc : data.meta.loaded_stream_cells) {
        JsonValue pair = JsonValue::make_array();
        pair.push_back(gc.x);
        pair.push_back(gc.z);
        jcells.push_back(std::move(pair));
    }
    jmeta.set("loaded_stream_cells", std::move(jcells));
    if (data.meta.active_sequence) {
        const SaveSequenceState& sq = *data.meta.active_sequence;
        JsonValue jseq = JsonValue::make_object();
        jseq.set("sequence_uri", sq.sequence_uri);
        jseq.set("sequence_name", sq.sequence_name);
        jseq.set("time_sec", static_cast<double>(canonical_f32(sq.time_sec)));
        jseq.set("playback_rate", static_cast<double>(canonical_f32(sq.playback_rate)));
        jseq.set("playing", sq.playing);
        jseq.set("paused", sq.paused);
        jseq.set("loop", sq.loop);
        jseq.set("start_cues_fired", sq.start_cues_fired);
        jseq.set("camera_overridden", sq.camera_overridden);
        jseq.set("camera_restored", sq.camera_restored);
        jseq.set("cues_fired_total", sq.cues_fired_total);
        JsonValue jcams = JsonValue::make_array();
        for (const SaveSequenceCameraBackup& cb : sq.camera_backups) {
            JsonValue jc = JsonValue::make_object();
            jc.set("name", cb.name);
            jc.set("position", f3_to_json(cb.position));
            jc.set("rotation", quat_to_json(cb.rotation));
            jc.set("scale", f3_to_json(cb.scale));
            jc.set("fov_y_deg", static_cast<double>(canonical_f32(cb.fov_y_deg)));
            jc.set("near_z", static_cast<double>(canonical_f32(cb.near_z)));
            jc.set("far_z", static_cast<double>(canonical_f32(cb.far_z)));
            jc.set("primary", cb.primary);
            jcams.push_back(std::move(jc));
        }
        jseq.set("camera_backups", std::move(jcams));
        jmeta.set("active_sequence", std::move(jseq));
    }
    root.set("meta", std::move(jmeta));

    // CustomBag
    JsonValue jbag = JsonValue::make_object();
    for (const auto& [k, val] : data.custom_bag.entries()) {
        JsonValue entry = JsonValue::make_object();
        if (const auto* bv = std::get_if<bool>(&val)) {
            entry.set("type", "bool");
            entry.set("value", *bv);
        } else if (const auto* iv = std::get_if<int64_t>(&val)) {
            entry.set("type", "int64");
            entry.set("value", i64_to_json(*iv));
        } else if (const auto* dv = std::get_if<double>(&val)) {
            entry.set("type", "double");
            entry.set("value", canonical_f64(*dv));
        } else if (const auto* sv = std::get_if<std::string>(&val)) {
            entry.set("type", "string");
            entry.set("value", *sv);
        } else if (const auto* vv = std::get_if<Vec3>(&val)) {
            entry.set("type", "vec3");
            entry.set("value", f3_to_json(vv->to_float3()));
        }
        jbag.set(k, std::move(entry));
    }
    root.set("custom_bag", std::move(jbag));

    // Entities
    JsonValue jents = JsonValue::make_array();
    for (const SaveEntitySnapshot& ent : data.entities) {
        JsonValue je = JsonValue::make_object();
        je.set("id", ent.id.to_string());
        je.set("name", ent.name);
        je.set("parent_id", ent.parent_id.is_valid() ? ent.parent_id.to_string() : std::string{});
        je.set("spawned_dynamically", ent.spawned_dynamically);
        je.set("has_mesh_renderer", ent.has_mesh_renderer);
        je.set("mesh_asset_id", u64_to_json(ent.mesh_asset_id));
        je.set("visible", ent.visible);
        je.set("cast_shadows", ent.cast_shadows);

        if (ent.transform) {
            JsonValue jt = JsonValue::make_object();
            jt.set("position", f3_to_json(ent.transform->position));
            jt.set("rotation", quat_to_json(ent.transform->rotation));
            jt.set("scale", f3_to_json(ent.transform->scale));
            je.set("transform", std::move(jt));
        }
        if (ent.rigid_body) {
            const auto& rb = *ent.rigid_body;
            JsonValue jrb = JsonValue::make_object();
            jrb.set("type", body_type_to_str(rb.type));
            jrb.set("mass", static_cast<double>(canonical_f32(rb.mass)));
            jrb.set("restitution", static_cast<double>(canonical_f32(rb.restitution)));
            jrb.set("friction", static_cast<double>(canonical_f32(rb.friction)));
            jrb.set("linear_damping", static_cast<double>(canonical_f32(rb.linear_damping)));
            jrb.set("angular_damping", static_cast<double>(canonical_f32(rb.angular_damping)));
            jrb.set("linear_velocity", f3_to_json(rb.linear_velocity));
            jrb.set("angular_velocity", f3_to_json(rb.angular_velocity));
            jrb.set("sleeping", rb.sleeping);
            jrb.set("sleep_timer", static_cast<double>(canonical_f32(rb.sleep_timer)));
            je.set("rigid_body", std::move(jrb));
        }
        if (ent.collider) {
            const auto& col = *ent.collider;
            JsonValue jcol = JsonValue::make_object();
            jcol.set("shape", shape_type_to_str(col.shape));
            jcol.set("half_extents", f3_to_json(col.half_extents));
            jcol.set("radius", static_cast<double>(canonical_f32(col.radius)));
            jcol.set("half_height", static_cast<double>(canonical_f32(col.half_height)));
            jcol.set("plane_normal", f3_to_json(col.plane_normal));
            jcol.set("plane_offset", static_cast<double>(canonical_f32(col.plane_offset)));
            jcol.set("collision_layer", col.collision_layer);
            jcol.set("collision_mask", col.collision_mask);
            jcol.set("is_trigger", col.is_trigger);
            jcol.set("enable_ccd", col.enable_ccd);
            je.set("collider", std::move(jcol));
        }
        if (ent.character_controller) {
            const auto& cc = *ent.character_controller;
            JsonValue jcc = JsonValue::make_object();
            jcc.set("radius", static_cast<double>(canonical_f32(cc.radius)));
            jcc.set("half_height", static_cast<double>(canonical_f32(cc.half_height)));
            jcc.set("max_slope_deg", static_cast<double>(canonical_f32(cc.max_slope_deg)));
            jcc.set("step_height", static_cast<double>(canonical_f32(cc.step_height)));
            jcc.set("skin_width", static_cast<double>(canonical_f32(cc.skin_width)));
            jcc.set("collision_layer", cc.collision_layer);
            jcc.set("collision_mask", cc.collision_mask);
            jcc.set("velocity", f3_to_json(cc.velocity));
            jcc.set("ground_normal", f3_to_json(cc.ground_normal));
            jcc.set("grounded", cc.grounded);
            jcc.set("hit_ceiling", cc.hit_ceiling);
            jcc.set("hit_wall", cc.hit_wall);
            jcc.set("stepped_up", cc.stepped_up);
            je.set("character_controller", std::move(jcc));
        }
        if (ent.skinned_mesh) {
            const auto& sk = *ent.skinned_mesh;
            JsonValue jsk = JsonValue::make_object();
            jsk.set("skeleton_asset_id", u64_to_json(sk.skeleton_asset_id));
            jsk.set("active_clip_index", sk.active_clip_index);
            jsk.set("time_sec", static_cast<double>(canonical_f32(sk.time_sec)));
            jsk.set("speed", static_cast<double>(canonical_f32(sk.speed)));
            jsk.set("playing", sk.playing);
            jsk.set("looping", sk.looping);
            JsonValue jlyrs = JsonValue::make_array();
            for (const SaveAnimLayerState& lyr : sk.layers) {
                JsonValue jl = JsonValue::make_object();
                jl.set("layer_index", lyr.layer_index);
                jl.set("clip_index", lyr.clip_index);
                jl.set("time_sec", static_cast<double>(canonical_f32(lyr.time_sec)));
                jl.set("speed", static_cast<double>(canonical_f32(lyr.speed)));
                jl.set("weight", static_cast<double>(canonical_f32(lyr.weight)));
                jl.set("playing", lyr.playing);
                jl.set("looping", lyr.looping);
                jl.set("param_1d", static_cast<double>(canonical_f32(lyr.param_1d)));
                jl.set("param_2d", f2_to_json(lyr.param_2d));
                jl.set("blend_phase", static_cast<double>(canonical_f32(lyr.blend_phase)));
                jlyrs.push_back(std::move(jl));
            }
            jsk.set("layers", std::move(jlyrs));
            je.set("skinned_mesh", std::move(jsk));
        }
        if (ent.audio_source) {
            const auto& au = *ent.audio_source;
            JsonValue jau = JsonValue::make_object();
            jau.set("clip_id", u64_to_json(au.clip_id));
            jau.set("volume", static_cast<double>(canonical_f32(au.volume)));
            jau.set("pitch", static_cast<double>(canonical_f32(au.pitch)));
            jau.set("min_distance", static_cast<double>(canonical_f32(au.min_distance)));
            jau.set("max_distance", static_cast<double>(canonical_f32(au.max_distance)));
            jau.set("looping", au.looping);
            jau.set("spatial", au.spatial);
            jau.set("playing", au.playing);
            jau.set("streamed", au.streamed);
            je.set("audio_source", std::move(jau));
        }
        if (ent.particle_emitter) {
            const auto& pe = *ent.particle_emitter;
            JsonValue jpe = JsonValue::make_object();
            jpe.set("seed", pe.seed);
            jpe.set("max_particles", pe.max_particles);
            jpe.set("spawn_rate", static_cast<double>(canonical_f32(pe.spawn_rate)));
            jpe.set("burst_count", pe.burst_count);
            jpe.set("burst_interval", static_cast<double>(canonical_f32(pe.burst_interval)));
            jpe.set("looping", pe.looping);
            jpe.set("enabled", pe.enabled);
            je.set("particle_emitter", std::move(jpe));
        }
        if (ent.nav_agent) {
            const auto& na = *ent.nav_agent;
            JsonValue jna = JsonValue::make_object();
            jna.set("radius", static_cast<double>(canonical_f32(na.radius)));
            jna.set("height", static_cast<double>(canonical_f32(na.height)));
            jna.set("max_speed", static_cast<double>(canonical_f32(na.max_speed)));
            jna.set("max_acceleration", static_cast<double>(canonical_f32(na.max_acceleration)));
            jna.set("target", f3_to_json(na.target));
            jna.set("has_target", na.has_target);
            jna.set("enabled", na.enabled);
            je.set("nav_agent", std::move(jna));
        }
        if (ent.script) {
            const auto& sc = *ent.script;
            JsonValue jsc = JsonValue::make_object();
            jsc.set("script_id", u64_to_json(sc.script_id));
            jsc.set("script_uri", sc.script_uri);
            jsc.set("is_native_module", sc.is_native_module);
            jsc.set("enabled", sc.enabled);
            jsc.set("vm_initialized", sc.vm_initialized);
            JsonValue jvars = JsonValue::make_array();
            for (const SaveScriptVmVar& sv : sc.vm_vars) {
                JsonValue jv = JsonValue::make_object();
                jv.set("name_hash", u64_to_json(sv.name_hash));
                jv.set("reg_idx", static_cast<uint32_t>(sv.reg_idx));
                jv.set("value", static_cast<double>(canonical_f32(sv.value)));
                jvars.push_back(std::move(jv));
            }
            jsc.set("vm_vars", std::move(jvars));
            JsonValue jregs = JsonValue::make_array();
            for (float rv : sc.vm_registers) {
                jregs.push_back(static_cast<double>(canonical_f32(rv)));
            }
            jsc.set("vm_registers", std::move(jregs));
            jsc.set("native_state_hex", bytes_to_hex(sc.native_state));
            je.set("script", std::move(jsc));
        }
        if (ent.ai_agent) {
            const auto& ai = *ent.ai_agent;
            JsonValue jai = JsonValue::make_object();
            jai.set("bt_asset_id", u64_to_json(ai.bt_asset_id));
            jai.set("sight_range", static_cast<double>(canonical_f32(ai.sight_range)));
            jai.set("fov_deg", static_cast<double>(canonical_f32(ai.fov_deg)));
            jai.set("eye_height", static_cast<double>(canonical_f32(ai.eye_height)));
            jai.set("hearing_range", static_cast<double>(canonical_f32(ai.hearing_range)));
            jai.set("hearing_threshold", static_cast<double>(canonical_f32(ai.hearing_threshold)));
            jai.set("memory_duration_sec", static_cast<double>(canonical_f32(ai.memory_duration_sec)));
            jai.set("los_collision_mask", ai.los_collision_mask);
            jai.set("team_id", ai.team_id);
            jai.set("patrol_a", f3_to_json(ai.patrol_a));
            jai.set("patrol_b", f3_to_json(ai.patrol_b));
            jai.set("has_patrol", ai.has_patrol);
            jai.set("enabled", ai.enabled);

            JsonValue jbb = JsonValue::make_array();
            for (const SaveBlackboardEntry& be : ai.blackboard) {
                JsonValue jb = JsonValue::make_object();
                jb.set("key", be.key);
                jb.set("type", static_cast<uint32_t>(be.value_type));
                jb.set("dirty", be.dirty);
                switch (be.value_type) {
                    case 1u: jb.set("val", be.bool_val); break;
                    case 2u: jb.set("val", static_cast<double>(be.int_val)); break;
                    case 3u: jb.set("val", static_cast<double>(canonical_f32(be.float_val))); break;
                    case 4u: jb.set("val", f3_to_json(be.vec3_val)); break;
                    case 5u: jb.set("val", be.entity_val.is_valid() ? be.entity_val.to_string() : std::string()); break;
                    case 6u: jb.set("val", be.string_val); break;
                    default: break;
                }
                jbb.push_back(std::move(jb));
            }
            jai.set("blackboard", std::move(jbb));

            JsonValue jbt = JsonValue::make_array();
            for (const SaveBtNodeMemory& bm : ai.bt_memory) {
                JsonValue jm = JsonValue::make_object();
                jm.set("node_id", bm.node_id);
                jm.set("active_child", bm.active_child);
                jm.set("repeat_done", bm.repeat_done);
                jm.set("elapsed_sec", static_cast<double>(canonical_f32(bm.elapsed_sec)));
                jm.set("cooldown_remaining", static_cast<double>(canonical_f32(bm.cooldown_remaining)));
                jm.set("last_status", static_cast<uint32_t>(bm.last_status));
                jm.set("started", bm.started);
                jbt.push_back(std::move(jm));
            }
            jai.set("bt_memory", std::move(jbt));

            JsonValue jmem = JsonValue::make_array();
            for (const SavePerceivedStimulus& pm : ai.memories) {
                JsonValue jp = JsonValue::make_object();
                jp.set("target_id", pm.target_id.is_valid() ? pm.target_id.to_string() : std::string());
                jp.set("last_known_pos", f3_to_json(pm.last_known_pos));
                jp.set("kind", static_cast<uint32_t>(pm.kind));
                jp.set("strength", static_cast<double>(canonical_f32(pm.strength)));
                jp.set("threat_multiplier", static_cast<double>(canonical_f32(pm.threat_multiplier)));
                jp.set("threat_score", static_cast<double>(canonical_f32(pm.threat_score)));
                jp.set("age_sec", static_cast<double>(canonical_f32(pm.age_sec)));
                jp.set("currently_sensed", pm.currently_sensed);
                jmem.push_back(std::move(jp));
            }
            jai.set("memories", std::move(jmem));
            je.set("ai_agent", std::move(jai));
        }
        if (ent.cloth) {
            const auto& cl = *ent.cloth;
            JsonValue jcl = JsonValue::make_object();
            jcl.set("cols", cl.cols);
            jcl.set("rows", cl.rows);
            jcl.set("width", static_cast<double>(canonical_f32(cl.width)));
            jcl.set("height", static_cast<double>(canonical_f32(cl.height)));
            jcl.set("bottom_width", static_cast<double>(canonical_f32(cl.bottom_width)));
            jcl.set("pin_mode", static_cast<uint32_t>(cl.pin_mode));
            jcl.set("use_gpu_compute", cl.use_gpu_compute);
            jcl.set("visible", cl.visible);
            jcl.set("cast_shadows", cl.cast_shadows);
            jcl.set("enabled", cl.enabled);
            jcl.set("sim_time", static_cast<double>(canonical_f32(cl.sim_time)));
            jcl.set("step_count", static_cast<double>(cl.step_count));
            jcl.set("torn_edge_count", cl.torn_edge_count);
            jcl.set("torn_triangle_count", cl.torn_triangle_count);
            auto vec_f3_json = [](const std::vector<Float3>& arr) {
                JsonValue a = JsonValue::make_array();
                for (const Float3& v : arr) a.push_back(f3_to_json(v));
                return a;
            };
            auto vec_u8_json = [](const std::vector<uint8_t>& arr) {
                JsonValue a = JsonValue::make_array();
                for (uint8_t v : arr) a.push_back(static_cast<uint32_t>(v));
                return a;
            };
            jcl.set("positions", vec_f3_json(cl.positions));
            jcl.set("prev_positions", vec_f3_json(cl.prev_positions));
            jcl.set("velocities", vec_f3_json(cl.velocities));
            JsonValue jim = JsonValue::make_array();
            for (float v : cl.inv_masses) jim.push_back(static_cast<double>(canonical_f32(v)));
            jcl.set("inv_masses", std::move(jim));
            jcl.set("stretch_active", vec_u8_json(cl.stretch_active));
            jcl.set("bend_active", vec_u8_json(cl.bend_active));
            jcl.set("tri_torn", vec_u8_json(cl.tri_torn));
            JsonValue jbp = JsonValue::make_array();
            for (const SaveClothBonePin& bp : cl.bone_pins) {
                JsonValue o = JsonValue::make_object();
                o.set("vertex_index", bp.vertex_index);
                o.set("bone_index", bp.bone_index);
                o.set("local_offset", f3_to_json(bp.local_offset));
                jbp.push_back(std::move(o));
            }
            jcl.set("bone_pins", std::move(jbp));
            je.set("cloth", std::move(jcl));
        }
        if (ent.hair) {
            const auto& hr = *ent.hair;
            JsonValue jhr = JsonValue::make_object();
            jhr.set("guide_strand_count", hr.guide_strand_count);
            jhr.set("points_per_strand", hr.points_per_strand);
            jhr.set("child_strands_per_guide", hr.child_strands_per_guide);
            jhr.set("spline_subdivisions", hr.spline_subdivisions);
            jhr.set("strand_length", static_cast<double>(canonical_f32(hr.strand_length)));
            jhr.set("use_gpu_compute", hr.use_gpu_compute);
            jhr.set("visible", hr.visible);
            jhr.set("cast_shadows", hr.cast_shadows);
            jhr.set("enabled", hr.enabled);
            jhr.set("sim_time", static_cast<double>(canonical_f32(hr.sim_time)));
            jhr.set("step_count", static_cast<double>(hr.step_count));
            auto vec_f3_json = [](const std::vector<Float3>& arr) {
                JsonValue a = JsonValue::make_array();
                for (const Float3& v : arr) a.push_back(f3_to_json(v));
                return a;
            };
            jhr.set("positions", vec_f3_json(hr.positions));
            jhr.set("prev_positions", vec_f3_json(hr.prev_positions));
            jhr.set("prev_frame_positions", vec_f3_json(hr.prev_frame_positions));
            jhr.set("velocities", vec_f3_json(hr.velocities));
            je.set("hair", std::move(jhr));
        }

        jents.push_back(std::move(je));
    }
    root.set("entities", std::move(jents));

    // Despawned entities
    JsonValue jdesp = JsonValue::make_array();
    for (const EntityId& did : data.despawned_entities) {
        jdesp.push_back(did.to_string());
    }
    root.set("despawned_entities", std::move(jdesp));

    // Physics warm-start manifolds
    JsonValue jman = JsonValue::make_array();
    for (const SavePhysicsManifold& m : data.physics_manifolds) {
        JsonValue jm = JsonValue::make_object();
        jm.set("entity_a", m.entity_a.to_string());
        jm.set("entity_b", m.entity_b.to_string());
        jm.set("normal", f3_to_json(m.normal));
        jm.set("t1", f3_to_json(m.t1));
        jm.set("t2", f3_to_json(m.t2));
        JsonValue jpts = JsonValue::make_array();
        for (uint32_t pi = 0; pi < m.point_count; ++pi) {
            const auto& pt = m.points[pi];
            JsonValue jp = JsonValue::make_object();
            jp.set("position", f3_to_json(pt.position));
            jp.set("feature_id", pt.feature_id);
            jp.set("normal_impulse", static_cast<double>(canonical_f32(pt.normal_impulse)));
            jp.set("tangent_impulse_0", static_cast<double>(canonical_f32(pt.tangent_impulse_0)));
            jp.set("tangent_impulse_1", static_cast<double>(canonical_f32(pt.tangent_impulse_1)));
            jpts.push_back(std::move(jp));
        }
        jm.set("points", std::move(jpts));
        jman.push_back(std::move(jm));
    }
    root.set("physics_manifolds", std::move(jman));

    if (out_final_header) {
        *out_final_header = hdr;
    }
    return dump_json(root, indent) + "\n";
}

Result<SaveGameData> deserialize_save_json(std::string_view json_text,
                                           const SaveMigrationRegistry* migrators) {
    if (json_text.size() > kMaxSavePayloadBytes * 4ULL) {
        return std::unexpected(make_error(ErrorCode::ParseError, "JSON save text exceeds maximum size"));
    }

    auto parsed_res = parse_json(json_text);
    if (!parsed_res) {
        return std::unexpected(parsed_res.error());
    }
    const JsonValue& root = *parsed_res;
    if (!root.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "JSON save root must be an object"));
    }

    auto fail = [](std::string msg) -> Result<SaveGameData> {
        return std::unexpected(make_error(ErrorCode::ParseError, std::move(msg)));
    };

    std::string magic_str;
    if (!json_to_str(root.find("magic"), magic_str, 16u) ||
        magic_str.size() != 4u ||
        std::memcmp(magic_str.data(), kSaveMagic, 4u) != 0) {
        return fail("Invalid JSON save magic (expected 'STSV')");
    }

    SaveGameData out{};
    std::memcpy(out.header.magic, kSaveMagic, 4u);
    if (!json_to_u32(root.find("version"), out.header.version)) {
        return fail("Missing or invalid JSON save version");
    }
    if (out.header.version == 0u) {
        return fail("Invalid JSON save version 0");
    }
    const uint32_t max_ver = migrators ? migrators->target_version() : kCurrentSaveVersion;
    if (out.header.version > max_ver) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported future JSON save version {} (max supported {})",
                        out.header.version, max_ver)));
    }

    if (!json_to_u64(root.find("scene_hash"), out.header.scene_hash) ||
        !json_to_u64(root.find("payload_bytes"), out.header.payload_bytes) ||
        !json_to_u64(root.find("checksum_fnv1a64"), out.header.checksum_fnv1a64) ||
        !json_to_u64(root.find("timestamp_unix"), out.header.timestamp_unix)) {
        return fail("Missing or invalid JSON save header fields");
    }
    if (out.header.payload_bytes > kMaxSavePayloadBytes) {
        return fail("JSON save payload_bytes exceeds maximum allowed size");
    }

    // Meta
    const JsonValue* jmeta = root.find("meta");
    if (!jmeta || !jmeta->is_object()) {
        return fail("Missing JSON save meta object");
    }
    if (!json_to_str(jmeta->find("scene_uri"), out.meta.scene_uri) ||
        !json_to_u32(jmeta->find("scene_schema_version"), out.meta.scene_schema_version) ||
        !json_to_f64(jmeta->find("sim_time"), out.meta.sim_time) ||
        !json_to_u64(jmeta->find("fixed_tick"), out.meta.fixed_tick) ||
        !json_to_f64(jmeta->find("fixed_dt"), out.meta.fixed_dt) ||
        !json_to_f32(jmeta->find("time_scale"), out.meta.time_scale) ||
        !json_to_f64(jmeta->find("clock_accumulator"), out.meta.clock_accumulator) ||
        !json_to_u64(jmeta->find("render_frame"), out.meta.render_frame) ||
        !json_to_bool(jmeta->find("paused"), out.meta.paused) ||
        !json_to_u64(jmeta->find("rng_seed"), out.meta.rng_seed) ||
        !json_to_f3(jmeta->find("gravity"), out.meta.gravity) ||
        !json_to_bool(jmeta->find("has_streaming_source"), out.meta.has_streaming_source) ||
        !json_to_f3(jmeta->find("streaming_source_pos"), out.meta.streaming_source_pos)) {
        return fail("Invalid JSON save meta fields");
    }
    if (const JsonValue* jcells = jmeta->find("loaded_stream_cells")) {
        if (!jcells->is_array() || jcells->array_val.size() > kMaxSaveStreamCells) {
            return fail("Invalid loaded_stream_cells in JSON save");
        }
        out.meta.loaded_stream_cells.reserve(jcells->array_val.size());
        for (const JsonValue& cpair : jcells->array_val) {
            if (!cpair.is_array() || cpair.array_val.size() != 2u) {
                return fail("Invalid GridCoord pair in JSON save");
            }
            GridCoord gc{};
            if (!json_to_i32(&cpair.array_val[0], gc.x) ||
                !json_to_i32(&cpair.array_val[1], gc.z)) {
                return fail("Invalid GridCoord values in JSON save");
            }
            out.meta.loaded_stream_cells.push_back(gc);
        }
    }
    if (const JsonValue* jseq = jmeta->find("active_sequence")) {
        if (!jseq->is_object()) {
            return fail("Invalid active_sequence object in JSON save");
        }
        SaveSequenceState sq{};
        if (!json_to_str(jseq->find("sequence_uri"), sq.sequence_uri) ||
            !json_to_str(jseq->find("sequence_name"), sq.sequence_name) ||
            !json_to_f32(jseq->find("time_sec"), sq.time_sec) ||
            !json_to_f32(jseq->find("playback_rate"), sq.playback_rate) ||
            !json_to_bool(jseq->find("playing"), sq.playing) ||
            !json_to_bool(jseq->find("paused"), sq.paused) ||
            !json_to_bool(jseq->find("loop"), sq.loop) ||
            !json_to_bool(jseq->find("start_cues_fired"), sq.start_cues_fired) ||
            !json_to_bool(jseq->find("camera_overridden"), sq.camera_overridden) ||
            !json_to_bool(jseq->find("camera_restored"), sq.camera_restored) ||
            !json_to_u32(jseq->find("cues_fired_total"), sq.cues_fired_total)) {
            return fail("Invalid active_sequence fields in JSON save");
        }
        if (const JsonValue* jcams = jseq->find("camera_backups")) {
            if (!jcams->is_array() || jcams->array_val.size() > kMaxSaveSequenceCameras) {
                return fail("Invalid active_sequence camera_backups in JSON save");
            }
            sq.camera_backups.reserve(jcams->array_val.size());
            for (const JsonValue& jc : jcams->array_val) {
                if (!jc.is_object()) {
                    return fail("Invalid sequence camera backup object in JSON save");
                }
                SaveSequenceCameraBackup cb{};
                if (!json_to_str(jc.find("name"), cb.name) ||
                    !json_to_f3(jc.find("position"), cb.position) ||
                    !json_to_quat(jc.find("rotation"), cb.rotation) ||
                    !json_to_f3(jc.find("scale"), cb.scale) ||
                    !json_to_f32(jc.find("fov_y_deg"), cb.fov_y_deg) ||
                    !json_to_f32(jc.find("near_z"), cb.near_z) ||
                    !json_to_f32(jc.find("far_z"), cb.far_z) ||
                    !json_to_bool(jc.find("primary"), cb.primary)) {
                    return fail("Invalid sequence camera backup entry in JSON save");
                }
                sq.camera_backups.push_back(std::move(cb));
            }
        }
        out.meta.active_sequence = std::move(sq);
    }

    // CustomBag
    const JsonValue* jbag = root.find("custom_bag");
    if (!jbag || !jbag->is_object() || jbag->object_val.size() > kMaxSaveCustomEntries) {
        return fail("Missing or invalid JSON custom_bag");
    }
    for (const auto& [k, entry] : jbag->object_val) {
        if (!entry.is_object()) return fail("custom_bag entry must be an object");
        std::string tstr;
        if (!json_to_str(entry.find("type"), tstr, 32u)) {
            return fail("custom_bag entry missing type");
        }
        const JsonValue* v = entry.find("value");
        if (tstr == "bool") {
            bool bv = false;
            if (!json_to_bool(v, bv)) return fail("Invalid bool in JSON custom_bag");
            out.custom_bag.set_bool(k, bv);
        } else if (tstr == "int64") {
            int64_t iv = 0;
            if (!json_to_i64(v, iv)) return fail("Invalid int64 in JSON custom_bag");
            out.custom_bag.set_int(k, iv);
        } else if (tstr == "double") {
            double dv = 0.0;
            if (!json_to_f64(v, dv)) return fail("Invalid double in JSON custom_bag");
            out.custom_bag.set_double(k, dv);
        } else if (tstr == "string") {
            std::string sv;
            if (!json_to_str(v, sv)) return fail("Invalid string in JSON custom_bag");
            out.custom_bag.set_string(k, std::move(sv));
        } else if (tstr == "vec3") {
            Float3 vv{};
            if (!json_to_f3(v, vv)) return fail("Invalid vec3 in JSON custom_bag");
            out.custom_bag.set_vec3(k, Vec3(vv));
        } else {
            return fail("Unknown custom_bag type '" + tstr + "'");
        }
    }

    // Entities
    const JsonValue* jents = root.find("entities");
    if (!jents || !jents->is_array() || jents->array_val.size() > kMaxSaveEntities) {
        return fail("Missing or invalid JSON entities array");
    }
    out.entities.reserve(jents->array_val.size());
    for (const JsonValue& je : jents->array_val) {
        if (!je.is_object()) return fail("Entity entry must be a JSON object");
        SaveEntitySnapshot ent{};
        if (!json_to_entity_id(je.find("id"), ent.id, false) ||
            !json_to_str(je.find("name"), ent.name) ||
            !json_to_entity_id(je.find("parent_id"), ent.parent_id, true) ||
            !json_to_bool(je.find("spawned_dynamically"), ent.spawned_dynamically) ||
            !json_to_bool(je.find("has_mesh_renderer"), ent.has_mesh_renderer) ||
            !json_to_u64(je.find("mesh_asset_id"), ent.mesh_asset_id) ||
            !json_to_bool(je.find("visible"), ent.visible) ||
            !json_to_bool(je.find("cast_shadows"), ent.cast_shadows)) {
            return fail("Invalid base fields on JSON entity");
        }

        if (const JsonValue* jt = je.find("transform")) {
            if (!jt->is_object()) return fail("Invalid JSON transform");
            SaveTransformState tf{};
            if (!json_to_f3(jt->find("position"), tf.position) ||
                !json_to_quat(jt->find("rotation"), tf.rotation) ||
                !json_to_f3(jt->find("scale"), tf.scale)) {
                return fail("Invalid fields in JSON transform");
            }
            ent.transform = tf;
        }
        if (const JsonValue* jrb = je.find("rigid_body")) {
            if (!jrb->is_object()) return fail("Invalid JSON rigid_body");
            SaveRigidBodyState rb{};
            std::string btype_s;
            if (!json_to_str(jrb->find("type"), btype_s, 32u) ||
                !str_to_body_type(btype_s, rb.type) ||
                !json_to_f32(jrb->find("mass"), rb.mass) ||
                !json_to_f32(jrb->find("restitution"), rb.restitution) ||
                !json_to_f32(jrb->find("friction"), rb.friction) ||
                !json_to_f32(jrb->find("linear_damping"), rb.linear_damping) ||
                !json_to_f32(jrb->find("angular_damping"), rb.angular_damping) ||
                !json_to_f3(jrb->find("linear_velocity"), rb.linear_velocity) ||
                !json_to_f3(jrb->find("angular_velocity"), rb.angular_velocity) ||
                !json_to_bool(jrb->find("sleeping"), rb.sleeping) ||
                !json_to_f32(jrb->find("sleep_timer"), rb.sleep_timer)) {
                return fail("Invalid fields in JSON rigid_body");
            }
            ent.rigid_body = rb;
        }
        if (const JsonValue* jcol = je.find("collider")) {
            if (!jcol->is_object()) return fail("Invalid JSON collider");
            SaveColliderState col{};
            std::string stype_s;
            if (!json_to_str(jcol->find("shape"), stype_s, 32u) ||
                !str_to_shape_type(stype_s, col.shape) ||
                !json_to_f3(jcol->find("half_extents"), col.half_extents) ||
                !json_to_f32(jcol->find("radius"), col.radius) ||
                !json_to_f32(jcol->find("half_height"), col.half_height) ||
                !json_to_f3(jcol->find("plane_normal"), col.plane_normal) ||
                !json_to_f32(jcol->find("plane_offset"), col.plane_offset) ||
                !json_to_u32(jcol->find("collision_layer"), col.collision_layer) ||
                !json_to_u32(jcol->find("collision_mask"), col.collision_mask) ||
                !json_to_bool(jcol->find("is_trigger"), col.is_trigger) ||
                !json_to_bool(jcol->find("enable_ccd"), col.enable_ccd)) {
                return fail("Invalid fields in JSON collider");
            }
            ent.collider = col;
        }
        if (const JsonValue* jcc = je.find("character_controller")) {
            if (!jcc->is_object()) return fail("Invalid JSON character_controller");
            SaveCharacterControllerState cc{};
            if (!json_to_f32(jcc->find("radius"), cc.radius) ||
                !json_to_f32(jcc->find("half_height"), cc.half_height) ||
                !json_to_f32(jcc->find("max_slope_deg"), cc.max_slope_deg) ||
                !json_to_f32(jcc->find("step_height"), cc.step_height) ||
                !json_to_f32(jcc->find("skin_width"), cc.skin_width) ||
                !json_to_u32(jcc->find("collision_layer"), cc.collision_layer) ||
                !json_to_u32(jcc->find("collision_mask"), cc.collision_mask) ||
                !json_to_f3(jcc->find("velocity"), cc.velocity) ||
                !json_to_f3(jcc->find("ground_normal"), cc.ground_normal) ||
                !json_to_bool(jcc->find("grounded"), cc.grounded) ||
                !json_to_bool(jcc->find("hit_ceiling"), cc.hit_ceiling) ||
                !json_to_bool(jcc->find("hit_wall"), cc.hit_wall) ||
                !json_to_bool(jcc->find("stepped_up"), cc.stepped_up)) {
                return fail("Invalid fields in JSON character_controller");
            }
            ent.character_controller = cc;
        }
        if (const JsonValue* jsk = je.find("skinned_mesh")) {
            if (!jsk->is_object()) return fail("Invalid JSON skinned_mesh");
            SaveSkinnedState sk{};
            if (!json_to_u64(jsk->find("skeleton_asset_id"), sk.skeleton_asset_id) ||
                !json_to_u32(jsk->find("active_clip_index"), sk.active_clip_index) ||
                !json_to_f32(jsk->find("time_sec"), sk.time_sec) ||
                !json_to_f32(jsk->find("speed"), sk.speed) ||
                !json_to_bool(jsk->find("playing"), sk.playing) ||
                !json_to_bool(jsk->find("looping"), sk.looping)) {
                return fail("Invalid fields in JSON skinned_mesh");
            }
            if (const JsonValue* jlyrs = jsk->find("layers")) {
                if (!jlyrs->is_array() || jlyrs->array_val.size() > kMaxSaveAnimLayers) {
                    return fail("Invalid JSON skinned_mesh layers");
                }
                sk.layers.reserve(jlyrs->array_val.size());
                for (const JsonValue& jl : jlyrs->array_val) {
                    if (!jl.is_object()) return fail("AnimLayer must be an object");
                    SaveAnimLayerState lyr{};
                    if (!json_to_u32(jl.find("layer_index"), lyr.layer_index) ||
                        !json_to_u32(jl.find("clip_index"), lyr.clip_index) ||
                        !json_to_f32(jl.find("time_sec"), lyr.time_sec) ||
                        !json_to_f32(jl.find("speed"), lyr.speed) ||
                        !json_to_f32(jl.find("weight"), lyr.weight) ||
                        !json_to_bool(jl.find("playing"), lyr.playing) ||
                        !json_to_bool(jl.find("looping"), lyr.looping) ||
                        !json_to_f32(jl.find("param_1d"), lyr.param_1d) ||
                        !json_to_f2(jl.find("param_2d"), lyr.param_2d) ||
                        !json_to_f32(jl.find("blend_phase"), lyr.blend_phase)) {
                        return fail("Invalid fields in JSON AnimLayer");
                    }
                    sk.layers.push_back(lyr);
                }
            }
            ent.skinned_mesh = std::move(sk);
        }
        if (const JsonValue* jau = je.find("audio_source")) {
            if (!jau->is_object()) return fail("Invalid JSON audio_source");
            SaveAudioState au{};
            if (!json_to_u64(jau->find("clip_id"), au.clip_id) ||
                !json_to_f32(jau->find("volume"), au.volume) ||
                !json_to_f32(jau->find("pitch"), au.pitch) ||
                !json_to_f32(jau->find("min_distance"), au.min_distance) ||
                !json_to_f32(jau->find("max_distance"), au.max_distance) ||
                !json_to_bool(jau->find("looping"), au.looping) ||
                !json_to_bool(jau->find("spatial"), au.spatial) ||
                !json_to_bool(jau->find("playing"), au.playing) ||
                !json_to_bool(jau->find("streamed"), au.streamed)) {
                return fail("Invalid fields in JSON audio_source");
            }
            ent.audio_source = au;
        }
        if (const JsonValue* jpe = je.find("particle_emitter")) {
            if (!jpe->is_object()) return fail("Invalid JSON particle_emitter");
            SaveParticleEmitterState pe{};
            if (!json_to_u32(jpe->find("seed"), pe.seed) ||
                !json_to_u32(jpe->find("max_particles"), pe.max_particles) ||
                !json_to_f32(jpe->find("spawn_rate"), pe.spawn_rate) ||
                !json_to_u32(jpe->find("burst_count"), pe.burst_count) ||
                !json_to_f32(jpe->find("burst_interval"), pe.burst_interval) ||
                !json_to_bool(jpe->find("looping"), pe.looping) ||
                !json_to_bool(jpe->find("enabled"), pe.enabled)) {
                return fail("Invalid fields in JSON particle_emitter");
            }
            ent.particle_emitter = pe;
        }
        if (const JsonValue* jna = je.find("nav_agent")) {
            if (!jna->is_object()) return fail("Invalid JSON nav_agent");
            SaveNavAgentState na{};
            if (!json_to_f32(jna->find("radius"), na.radius) ||
                !json_to_f32(jna->find("height"), na.height) ||
                !json_to_f32(jna->find("max_speed"), na.max_speed) ||
                !json_to_f32(jna->find("max_acceleration"), na.max_acceleration) ||
                !json_to_f3(jna->find("target"), na.target) ||
                !json_to_bool(jna->find("has_target"), na.has_target) ||
                !json_to_bool(jna->find("enabled"), na.enabled)) {
                return fail("Invalid fields in JSON nav_agent");
            }
            ent.nav_agent = na;
        }
        if (const JsonValue* jsc = je.find("script")) {
            if (!jsc->is_object()) return fail("Invalid JSON script");
            SaveScriptState sc{};
            if (!json_to_u64(jsc->find("script_id"), sc.script_id) ||
                !json_to_str(jsc->find("script_uri"), sc.script_uri) ||
                !json_to_bool(jsc->find("is_native_module"), sc.is_native_module) ||
                !json_to_bool(jsc->find("enabled"), sc.enabled) ||
                !json_to_bool(jsc->find("vm_initialized"), sc.vm_initialized)) {
                return fail("Invalid base fields in JSON script");
            }
            if (const JsonValue* jvars = jsc->find("vm_vars")) {
                if (!jvars->is_array() || jvars->array_val.size() > kMaxSaveVmVars) {
                    return fail("Invalid JSON vm_vars");
                }
                sc.vm_vars.reserve(jvars->array_val.size());
                for (const JsonValue& jv : jvars->array_val) {
                    if (!jv.is_object()) return fail("vm_var entry must be an object");
                    SaveScriptVmVar sv{};
                    if (!json_to_u64(jv.find("name_hash"), sv.name_hash) ||
                        !json_to_u16(jv.find("reg_idx"), sv.reg_idx) ||
                        !json_to_f32(jv.find("value"), sv.value)) {
                        return fail("Invalid fields in JSON vm_var");
                    }
                    sc.vm_vars.push_back(sv);
                }
            }
            if (const JsonValue* jregs = jsc->find("vm_registers")) {
                if (!jregs->is_array() || jregs->array_val.size() > kMaxSaveVmRegs) {
                    return fail("Invalid JSON vm_registers");
                }
                sc.vm_registers.resize(jregs->array_val.size());
                for (size_t ri = 0; ri < jregs->array_val.size(); ++ri) {
                    if (!json_to_f32(&jregs->array_val[ri], sc.vm_registers[ri])) {
                        return fail("Invalid float in JSON vm_registers");
                    }
                }
            }
            if (const JsonValue* jhex = jsc->find("native_state_hex")) {
                if (!jhex->is_string() ||
                    !hex_to_bytes(jhex->string_val, sc.native_state, kMaxSaveBlobBytes)) {
                    return fail("Invalid native_state_hex in JSON script");
                }
            }
            ent.script = std::move(sc);
        }
        if (const JsonValue* jai = je.find("ai_agent")) {
            if (!jai->is_object()) return fail("Invalid JSON ai_agent");
            SaveAiAgentState ai{};
            if (!json_to_u64(jai->find("bt_asset_id"), ai.bt_asset_id) ||
                !json_to_f32(jai->find("sight_range"), ai.sight_range) ||
                !json_to_f32(jai->find("fov_deg"), ai.fov_deg) ||
                !json_to_f32(jai->find("eye_height"), ai.eye_height) ||
                !json_to_f32(jai->find("hearing_range"), ai.hearing_range) ||
                !json_to_f32(jai->find("hearing_threshold"), ai.hearing_threshold) ||
                !json_to_f32(jai->find("memory_duration_sec"), ai.memory_duration_sec) ||
                !json_to_u32(jai->find("los_collision_mask"), ai.los_collision_mask) ||
                !json_to_u32(jai->find("team_id"), ai.team_id) ||
                !json_to_f3(jai->find("patrol_a"), ai.patrol_a) ||
                !json_to_f3(jai->find("patrol_b"), ai.patrol_b) ||
                !json_to_bool(jai->find("has_patrol"), ai.has_patrol) ||
                !json_to_bool(jai->find("enabled"), ai.enabled)) {
                return fail("Invalid base fields in JSON ai_agent");
            }
            if (const JsonValue* jbb = jai->find("blackboard")) {
                if (!jbb->is_array() || jbb->array_val.size() > kMaxSaveBlackboardEntries) {
                    return fail("Invalid JSON ai_agent.blackboard");
                }
                ai.blackboard.reserve(jbb->array_val.size());
                for (const JsonValue& jb : jbb->array_val) {
                    if (!jb.is_object()) return fail("blackboard entry must be object");
                    SaveBlackboardEntry be{};
                    uint32_t vtype = 0u;
                    if (!json_to_str(jb.find("key"), be.key) ||
                        !json_to_u32(jb.find("type"), vtype) || vtype > 6u ||
                        !json_to_bool(jb.find("dirty"), be.dirty)) {
                        return fail("Invalid JSON blackboard entry header");
                    }
                    be.value_type = static_cast<uint8_t>(vtype);
                    const JsonValue* jv = jb.find("val");
                    bool ok = true;
                    switch (be.value_type) {
                        case 0u: break;
                        case 1u: ok = json_to_bool(jv, be.bool_val); break;
                        case 2u: ok = json_to_i32(jv, be.int_val); break;
                        case 3u: ok = json_to_f32(jv, be.float_val); break;
                        case 4u: ok = json_to_f3(jv, be.vec3_val); break;
                        case 5u: ok = json_to_entity_id(jv, be.entity_val, true); break;
                        case 6u: ok = json_to_str(jv, be.string_val); break;
                        default: ok = false; break;
                    }
                    if (!ok) return fail("Invalid JSON blackboard entry value");
                    ai.blackboard.push_back(std::move(be));
                }
            }
            if (const JsonValue* jbt = jai->find("bt_memory")) {
                if (!jbt->is_array() || jbt->array_val.size() > kMaxSaveBtMemory) {
                    return fail("Invalid JSON ai_agent.bt_memory");
                }
                ai.bt_memory.reserve(jbt->array_val.size());
                for (const JsonValue& jm : jbt->array_val) {
                    if (!jm.is_object()) return fail("bt_memory entry must be object");
                    SaveBtNodeMemory bm{};
                    uint32_t lst = 0u;
                    if (!json_to_u32(jm.find("node_id"), bm.node_id) ||
                        !json_to_u32(jm.find("active_child"), bm.active_child) ||
                        !json_to_u32(jm.find("repeat_done"), bm.repeat_done) ||
                        !json_to_f32(jm.find("elapsed_sec"), bm.elapsed_sec) ||
                        !json_to_f32(jm.find("cooldown_remaining"), bm.cooldown_remaining) ||
                        !json_to_u32(jm.find("last_status"), lst) || lst > 2u ||
                        !json_to_bool(jm.find("started"), bm.started)) {
                        return fail("Invalid JSON bt_memory entry");
                    }
                    bm.last_status = static_cast<uint8_t>(lst);
                    ai.bt_memory.push_back(bm);
                }
            }
            if (const JsonValue* jmem = jai->find("memories")) {
                if (!jmem->is_array() || jmem->array_val.size() > kMaxSaveAiMemories) {
                    return fail("Invalid JSON ai_agent.memories");
                }
                ai.memories.reserve(jmem->array_val.size());
                for (const JsonValue& jp : jmem->array_val) {
                    if (!jp.is_object()) return fail("ai memory entry must be object");
                    SavePerceivedStimulus pm{};
                    uint32_t kind = 0u;
                    if (!json_to_entity_id(jp.find("target_id"), pm.target_id, true) ||
                        !json_to_f3(jp.find("last_known_pos"), pm.last_known_pos) ||
                        !json_to_u32(jp.find("kind"), kind) || kind > 1u ||
                        !json_to_f32(jp.find("strength"), pm.strength) ||
                        !json_to_f32(jp.find("threat_score"), pm.threat_score) ||
                        !json_to_f32(jp.find("age_sec"), pm.age_sec) ||
                        !json_to_bool(jp.find("currently_sensed"), pm.currently_sensed)) {
                        return fail("Invalid JSON ai memory entry");
                    }
                    if (const JsonValue* tm = jp.find("threat_multiplier")) {
                        if (!json_to_f32(tm, pm.threat_multiplier)) {
                            return fail("Invalid JSON ai memory threat_multiplier");
                        }
                    }
                    pm.kind = static_cast<uint8_t>(kind);
                    ai.memories.push_back(pm);
                }
            }
            ent.ai_agent = std::move(ai);
        }
        if (const JsonValue* jcl = je.find("cloth")) {
            if (!jcl->is_object()) return fail("Invalid JSON cloth");
            SaveClothState cl{};
            uint32_t pm = 0u;
            if (!json_to_u32(jcl->find("cols"), cl.cols) ||
                !json_to_u32(jcl->find("rows"), cl.rows) ||
                !json_to_f32(jcl->find("width"), cl.width) ||
                !json_to_f32(jcl->find("height"), cl.height) ||
                !json_to_f32(jcl->find("bottom_width"), cl.bottom_width) ||
                !json_to_u32(jcl->find("pin_mode"), pm) || pm > 4u ||
                !json_to_bool(jcl->find("use_gpu_compute"), cl.use_gpu_compute) ||
                !json_to_bool(jcl->find("visible"), cl.visible) ||
                !json_to_bool(jcl->find("cast_shadows"), cl.cast_shadows) ||
                !json_to_bool(jcl->find("enabled"), cl.enabled) ||
                !json_to_f32(jcl->find("sim_time"), cl.sim_time) ||
                !json_to_u64(jcl->find("step_count"), cl.step_count) ||
                !json_to_u32(jcl->find("torn_edge_count"), cl.torn_edge_count) ||
                !json_to_u32(jcl->find("torn_triangle_count"), cl.torn_triangle_count)) {
                return fail("Invalid base fields in JSON cloth");
            }
            cl.pin_mode = static_cast<uint8_t>(pm);
            auto read_f3_arr = [&](const char* k, std::vector<Float3>& dst, size_t max_n) -> bool {
                const JsonValue* a = jcl->find(k);
                if (!a || !a->is_array() || a->array_val.size() > max_n) return false;
                dst.resize(a->array_val.size());
                for (size_t i = 0u; i < a->array_val.size(); ++i) {
                    if (!json_to_f3(&a->array_val[i], dst[i])) return false;
                }
                return true;
            };
            auto read_u8_arr = [&](const char* k, std::vector<uint8_t>& dst, size_t max_n) -> bool {
                const JsonValue* a = jcl->find(k);
                if (!a || !a->is_array() || a->array_val.size() > max_n) return false;
                dst.resize(a->array_val.size());
                for (size_t i = 0u; i < a->array_val.size(); ++i) {
                    uint32_t v = 0u;
                    if (!json_to_u32(&a->array_val[i], v) || v > 255u) return false;
                    dst[i] = static_cast<uint8_t>(v);
                }
                return true;
            };
            if (!read_f3_arr("positions", cl.positions, kMaxSaveClothVerts) ||
                !read_f3_arr("prev_positions", cl.prev_positions, kMaxSaveClothVerts) ||
                !read_f3_arr("velocities", cl.velocities, kMaxSaveClothVerts)) {
                return fail("Invalid JSON cloth particle arrays");
            }
            const JsonValue* jim = jcl->find("inv_masses");
            if (!jim || !jim->is_array() || jim->array_val.size() > kMaxSaveClothVerts) return fail("Invalid JSON cloth inv_masses");
            cl.inv_masses.resize(jim->array_val.size());
            for (size_t i = 0u; i < jim->array_val.size(); ++i) {
                if (!json_to_f32(&jim->array_val[i], cl.inv_masses[i])) return fail("Invalid JSON cloth inv_mass");
            }
            if (!read_u8_arr("stretch_active", cl.stretch_active, kMaxSaveClothConstraints) ||
                !read_u8_arr("bend_active", cl.bend_active, kMaxSaveClothConstraints) ||
                !read_u8_arr("tri_torn", cl.tri_torn, kMaxSaveClothConstraints)) {
                return fail("Invalid JSON cloth constraint flags");
            }
            if (const JsonValue* jbp = jcl->find("bone_pins")) {
                if (!jbp->is_array() || jbp->array_val.size() > kMaxSaveClothVerts) {
                    return fail("Invalid JSON cloth bone_pins");
                }
                cl.bone_pins.resize(jbp->array_val.size());
                for (size_t i = 0u; i < jbp->array_val.size(); ++i) {
                    const JsonValue& o = jbp->array_val[i];
                    if (!o.is_object() ||
                        !json_to_u32(o.find("vertex_index"), cl.bone_pins[i].vertex_index) ||
                        !json_to_u32(o.find("bone_index"), cl.bone_pins[i].bone_index) ||
                        !json_to_f3(o.find("local_offset"), cl.bone_pins[i].local_offset)) {
                        return fail("Invalid JSON cloth bone_pin entry");
                    }
                }
            }
            ent.cloth = std::move(cl);
        }
        if (const JsonValue* jhr = je.find("hair")) {
            if (!jhr->is_object()) return fail("Invalid JSON hair");
            SaveHairState hr{};
            if (!json_to_u32(jhr->find("guide_strand_count"), hr.guide_strand_count) ||
                !json_to_u32(jhr->find("points_per_strand"), hr.points_per_strand) ||
                !json_to_u32(jhr->find("child_strands_per_guide"), hr.child_strands_per_guide) ||
                !json_to_u32(jhr->find("spline_subdivisions"), hr.spline_subdivisions) ||
                !json_to_f32(jhr->find("strand_length"), hr.strand_length) ||
                !json_to_bool(jhr->find("use_gpu_compute"), hr.use_gpu_compute) ||
                !json_to_bool(jhr->find("visible"), hr.visible) ||
                !json_to_bool(jhr->find("cast_shadows"), hr.cast_shadows) ||
                !json_to_bool(jhr->find("enabled"), hr.enabled) ||
                !json_to_f32(jhr->find("sim_time"), hr.sim_time) ||
                !json_to_u64(jhr->find("step_count"), hr.step_count)) {
                return fail("Invalid base fields in JSON hair");
            }
            auto read_f3_arr = [&](const char* k, std::vector<Float3>& dst, size_t max_n) -> bool {
                const JsonValue* a = jhr->find(k);
                if (!a || !a->is_array() || a->array_val.size() > max_n) return false;
                dst.resize(a->array_val.size());
                for (size_t i = 0u; i < a->array_val.size(); ++i) {
                    if (!json_to_f3(&a->array_val[i], dst[i])) return false;
                }
                return true;
            };
            if (!read_f3_arr("positions", hr.positions, kMaxSaveHairPoints) ||
                !read_f3_arr("prev_positions", hr.prev_positions, kMaxSaveHairPoints) ||
                !read_f3_arr("prev_frame_positions", hr.prev_frame_positions, kMaxSaveHairPoints) ||
                !read_f3_arr("velocities", hr.velocities, kMaxSaveHairPoints)) {
                return fail("Invalid JSON hair point arrays");
            }
            ent.hair = std::move(hr);
        }

        out.entities.push_back(std::move(ent));
    }

    // Despawned entities
    if (const JsonValue* jdesp = root.find("despawned_entities")) {
        if (!jdesp->is_array() || jdesp->array_val.size() > kMaxSaveEntities) {
            return fail("Invalid JSON despawned_entities");
        }
        out.despawned_entities.reserve(jdesp->array_val.size());
        for (const JsonValue& jd : jdesp->array_val) {
            EntityId did{};
            if (!json_to_entity_id(&jd, did, false)) {
                return fail("Invalid EntityId in JSON despawned_entities");
            }
            out.despawned_entities.push_back(did);
        }
    }

    // Physics warm-start manifolds
    if (const JsonValue* jman = root.find("physics_manifolds")) {
        if (!jman->is_array() || jman->array_val.size() > kMaxSavePhysicsManifolds) {
            return fail("Invalid JSON physics_manifolds");
        }
        out.physics_manifolds.reserve(jman->array_val.size());
        for (const JsonValue& jm : jman->array_val) {
            if (!jm.is_object()) return fail("physics_manifold entry must be an object");
            SavePhysicsManifold m{};
            const JsonValue* jpts = jm.find("points");
            if (!json_to_entity_id(jm.find("entity_a"), m.entity_a, false) ||
                !json_to_entity_id(jm.find("entity_b"), m.entity_b, false) ||
                !json_to_f3(jm.find("normal"), m.normal) ||
                !json_to_f3(jm.find("t1"), m.t1) ||
                !json_to_f3(jm.find("t2"), m.t2) ||
                !jpts || !jpts->is_array() || jpts->array_val.size() > 4u) {
                return fail("Invalid fields in JSON physics_manifold");
            }
            m.point_count = static_cast<uint32_t>(jpts->array_val.size());
            for (uint32_t pi = 0; pi < m.point_count; ++pi) {
                const JsonValue& jp = jpts->array_val[pi];
                if (!jp.is_object()) return fail("physics_manifold point must be an object");
                auto& pt = m.points[pi];
                if (!json_to_f3(jp.find("position"), pt.position) ||
                    !json_to_u32(jp.find("feature_id"), pt.feature_id) ||
                    !json_to_f32(jp.find("normal_impulse"), pt.normal_impulse) ||
                    !json_to_f32(jp.find("tangent_impulse_0"), pt.tangent_impulse_0) ||
                    !json_to_f32(jp.find("tangent_impulse_1"), pt.tangent_impulse_1)) {
                    return fail("Invalid fields in JSON physics contact point");
                }
            }
            out.physics_manifolds.push_back(m);
        }
    }

    if (auto vst = validate_save_data(out); !vst) {
        return std::unexpected(vst.error());
    }

    // Verify canonical payload length & FNV-1a checksum against header!
    SceneVector<uint8_t> canonical_payload;
    if (auto est = encode_payload(out, canonical_payload); !est) {
        return std::unexpected(make_error(ErrorCode::ParseError, est.error().message));
    }
    if (static_cast<uint64_t>(canonical_payload.size()) != out.header.payload_bytes) {
        return fail("JSON save payload_bytes does not match decoded schema");
    }
    const uint64_t expected_checksum = compute_save_checksum(
        out.header, std::span<const uint8_t>(canonical_payload.data(), canonical_payload.size()));
    if (expected_checksum != out.header.checksum_fnv1a64) {
        return fail("JSON save FNV-1a checksum mismatch (corrupted or tampered file)");
    }

    if (migrators != nullptr && out.header.version < migrators->target_version()) {
        auto mres = migrators->migrate(out);
        if (!mres) {
            return std::unexpected(mres.error());
        }
        if (auto vst = validate_save_data(out); !vst) {
            return std::unexpected(vst.error());
        }
        if (auto rst = refresh_header_integrity(out); !rst) {
            return std::unexpected(rst.error());
        }
    }

    return out;
}

// --- Deterministic ECS Snapshot & Restoration ---

Result<SaveGameData> capture_save_state(const ecs::World& world,
                                        const SaveCaptureContext& ctx,
                                        const SaveCaptureHooks& hooks) {
    SaveGameData save{};
    std::memcpy(save.header.magic, kSaveMagic, 4u);
    save.header.version = kCurrentSaveVersion;
    save.header.scene_hash = ctx.scene_hash;
    save.header.timestamp_unix = (ctx.timestamp_unix != 0u) ? ctx.timestamp_unix : current_unix_timestamp();

    save.meta.scene_uri = ctx.scene_uri;
    save.meta.scene_schema_version = ctx.scene_schema_version;
    save.meta.sim_time = canonical_f64(ctx.sim_time);
    save.meta.fixed_tick = ctx.fixed_tick;
    save.meta.fixed_dt = canonical_f64(ctx.fixed_dt);
    save.meta.time_scale = canonical_f32(ctx.time_scale);
    save.meta.clock_accumulator = canonical_f64(ctx.clock_accumulator);
    save.meta.render_frame = ctx.render_frame;
    save.meta.paused = ctx.paused;
    save.meta.rng_seed = ctx.rng_seed;
    save.meta.gravity = ctx.gravity;
    save.meta.has_streaming_source = ctx.has_streaming_source;
    save.meta.streaming_source_pos = ctx.streaming_source_pos;
    save.meta.loaded_stream_cells = ctx.loaded_stream_cells;
    save.meta.active_sequence = ctx.active_sequence;
    save.custom_bag = ctx.custom_bag;

    std::unordered_set<EntityId> base_id_set;
    if (ctx.base_scene_entity_ids) {
        base_id_set.reserve(ctx.base_scene_entity_ids->size());
        for (const EntityId& bid : *ctx.base_scene_entity_ids) {
            if (bid.is_valid()) {
                base_id_set.insert(bid);
            }
        }
    }

    // Collect all unique alive gameplay entities across component archetypes.
    std::unordered_set<uint64_t> seen_packed;
    std::vector<ecs::Entity> collected;
    collected.reserve(world.alive_count());

    auto collect_entity = [&](ecs::Entity e) {
        if (!world.is_alive(e) || is_non_saveable_auxiliary_entity(world, e)) {
            return;
        }
        if (seen_packed.insert(e.packed()).second) {
            collected.push_back(e);
        }
    };

    world.each<ecs::PersistentIdComponent>([&](ecs::Entity e, const ecs::PersistentIdComponent&) { collect_entity(e); });
    world.each<ecs::TransformComponent>([&](ecs::Entity e, const ecs::TransformComponent&) { collect_entity(e); });
    world.each<ecs::MeshRendererComponent>([&](ecs::Entity e, const ecs::MeshRendererComponent&) { collect_entity(e); });
    world.each<ecs::RigidBodyDescComponent>([&](ecs::Entity e, const ecs::RigidBodyDescComponent&) { collect_entity(e); });
    world.each<ecs::ColliderDescComponent>([&](ecs::Entity e, const ecs::ColliderDescComponent&) { collect_entity(e); });
    world.each<ecs::CharacterControllerComponent>([&](ecs::Entity e, const ecs::CharacterControllerComponent&) { collect_entity(e); });
    world.each<ecs::SkinnedMeshComponent>([&](ecs::Entity e, const ecs::SkinnedMeshComponent&) { collect_entity(e); });
    world.each<ecs::AudioSourceComponent>([&](ecs::Entity e, const ecs::AudioSourceComponent&) { collect_entity(e); });
    world.each<ecs::ParticleEmitterComponent>([&](ecs::Entity e, const ecs::ParticleEmitterComponent&) { collect_entity(e); });
    world.each<ecs::NavAgentComponent>([&](ecs::Entity e, const ecs::NavAgentComponent&) { collect_entity(e); });
    world.each<ecs::ScriptComponent>([&](ecs::Entity e, const ecs::ScriptComponent&) { collect_entity(e); });
    world.each<ecs::AiAgentComponent>([&](ecs::Entity e, const ecs::AiAgentComponent&) { collect_entity(e); });
    world.each<ecs::ClothComponent>([&](ecs::Entity e, const ecs::ClothComponent&) { collect_entity(e); });
    world.each<ecs::HairComponent>([&](ecs::Entity e, const ecs::HairComponent&) { collect_entity(e); });

    // Resolve unique EntityIds for all collected entities first so parent_id resolution works.
    std::unordered_map<uint64_t, EntityId> packed_to_id;
    packed_to_id.reserve(collected.size());
    std::unordered_set<EntityId> used_ids;
    used_ids.reserve(collected.size());

    // First pass: register explicit PersistentIdComponents so derived IDs never collide with them.
    for (ecs::Entity e : collected) {
        if (const auto* pid = world.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
            const EntityId id{pid->hi, pid->lo};
            packed_to_id[e.packed()] = id;
            used_ids.insert(id);
        }
    }
    for (ecs::Entity e : collected) {
        if (packed_to_id.contains(e.packed())) continue;
        bool had_explicit = false;
        EntityId id = resolve_entity_persistent_id(world, e, had_explicit);
        uint64_t salt = 1u;
        while (!id.is_valid() || used_ids.contains(id)) {
            id = EntityId::from_seed(id.hi ^ salt, id.lo + (salt * 0x9E3779B97F4A7C15ULL));
            ++salt;
        }
        packed_to_id[e.packed()] = id;
        used_ids.insert(id);
    }

    save.entities.reserve(collected.size());
    for (ecs::Entity e : collected) {
        SaveEntitySnapshot snap{};
        snap.id = packed_to_id.at(e.packed());

        if (const auto* nc = world.get<ecs::NameComponent>(e)) {
            snap.name = std::string(nc->view());
        }
        if (const auto* hc = world.get<ecs::HierarchyComponent>(e); hc && hc->parent.is_valid()) {
            if (auto pit = packed_to_id.find(hc->parent.packed()); pit != packed_to_id.end()) {
                snap.parent_id = pit->second;
            }
        }
        if (ctx.base_scene_entity_ids) {
            snap.spawned_dynamically = !base_id_set.contains(snap.id);
        } else {
            const auto* pid = world.get<ecs::PersistentIdComponent>(e);
            snap.spawned_dynamically = !(pid && pid->is_valid());
        }

        if (const auto* mr = world.get<ecs::MeshRendererComponent>(e)) {
            snap.has_mesh_renderer = true;
            snap.mesh_asset_id = mr->mesh_asset_id;
            snap.visible = mr->visible;
            snap.cast_shadows = mr->cast_shadows;
        }

        if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
            snap.transform = SaveTransformState{tf->position, tf->rotation, tf->scale};
        }

        if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(e)) {
            SaveRigidBodyState rbs{};
            rbs.type = rb->type;
            rbs.mass = rb->mass;
            rbs.restitution = rb->restitution;
            rbs.friction = rb->friction;
            rbs.linear_damping = rb->linear_damping;
            rbs.angular_damping = rb->angular_damping;
            rbs.linear_velocity = rb->linear_velocity;
            rbs.angular_velocity = rb->angular_velocity;
            rbs.sleeping = (rb->type == ecs::BodyType::Static);
            rbs.sleep_timer = 0.0f;

            if (hooks.query_physics_body) {
                Float3 p_pos = snap.transform ? snap.transform->position : Float3{0.0f, 0.0f, 0.0f};
                Quat p_rot = snap.transform ? snap.transform->rotation : Quat::identity();
                Float3 p_lv = rbs.linear_velocity;
                Float3 p_av = rbs.angular_velocity;
                bool p_sleep = rbs.sleeping;
                float p_stimer = 0.0f;
                if (hooks.query_physics_body(e, p_pos, p_rot, p_lv, p_av, p_sleep, p_stimer)) {
                    if (snap.transform) {
                        snap.transform->position = p_pos;
                        snap.transform->rotation = p_rot;
                    }
                    rbs.linear_velocity = p_lv;
                    rbs.angular_velocity = p_av;
                    rbs.sleeping = p_sleep;
                    rbs.sleep_timer = p_stimer;
                }
            }
            snap.rigid_body = rbs;
        }

        if (const auto* col = world.get<ecs::ColliderDescComponent>(e)) {
            snap.collider = SaveColliderState{
                col->shape,
                col->half_extents,
                col->radius,
                col->half_height,
                col->plane_normal,
                col->plane_offset,
                col->collision_layer,
                col->collision_mask,
                col->is_trigger,
                col->enable_ccd
            };
        }

        if (const auto* cc = world.get<ecs::CharacterControllerComponent>(e)) {
            snap.character_controller = SaveCharacterControllerState{
                cc->radius,
                cc->half_height,
                cc->max_slope_deg,
                cc->step_height,
                cc->skin_width,
                cc->collision_layer,
                cc->collision_mask,
                cc->velocity,
                cc->ground_normal,
                cc->grounded,
                cc->hit_ceiling,
                cc->hit_wall,
                cc->stepped_up
            };
        }

        if (const auto* sk = world.get<ecs::SkinnedMeshComponent>(e)) {
            SaveSkinnedState sks{};
            sks.skeleton_asset_id = sk->skeleton_asset_id;
            sks.active_clip_index = sk->active_clip_index;
            sks.time_sec = sk->time_sec;
            sks.speed = sk->speed;
            sks.playing = sk->playing;
            sks.looping = sk->looping;
            if (hooks.capture_animation_state) {
                hooks.capture_animation_state(e, sks);
            }
            snap.skinned_mesh = std::move(sks);
        }

        if (const auto* au = world.get<ecs::AudioSourceComponent>(e)) {
            snap.audio_source = SaveAudioState{
                au->clip_id,
                au->volume,
                au->pitch,
                au->min_distance,
                au->max_distance,
                au->looping,
                au->spatial,
                au->playing,
                au->streamed
            };
        }

        if (const auto* pe = world.get<ecs::ParticleEmitterComponent>(e)) {
            snap.particle_emitter = SaveParticleEmitterState{
                pe->seed,
                pe->max_particles,
                pe->spawn_rate,
                pe->burst_count,
                pe->burst_interval,
                pe->looping,
                pe->enabled
            };
        }

        if (const auto* na = world.get<ecs::NavAgentComponent>(e)) {
            snap.nav_agent = SaveNavAgentState{
                na->radius,
                na->height,
                na->max_speed,
                na->max_acceleration,
                na->target,
                na->has_target,
                na->enabled
            };
        }

        if (const auto* sc = world.get<ecs::ScriptComponent>(e)) {
            SaveScriptState scs{};
            scs.script_id = sc->script_id;
            scs.enabled = sc->enabled;
            if (hooks.capture_script_state) {
                if (auto sst = hooks.capture_script_state(e, *sc, scs); !sst) {
                    return std::unexpected(sst.error());
                }
            }
            snap.script = std::move(scs);
        }

        if (const auto* ai = world.get<ecs::AiAgentComponent>(e)) {
            SaveAiAgentState ais{};
            ais.bt_asset_id = ai->bt_asset_id;
            ais.sight_range = ai->sight_range;
            ais.fov_deg = ai->fov_deg;
            ais.eye_height = ai->eye_height;
            ais.hearing_range = ai->hearing_range;
            ais.hearing_threshold = ai->hearing_threshold;
            ais.memory_duration_sec = ai->memory_duration_sec;
            ais.los_collision_mask = ai->los_collision_mask;
            ais.team_id = ai->team_id;
            ais.patrol_a = ai->patrol_a;
            ais.patrol_b = ai->patrol_b;
            ais.has_patrol = ai->has_patrol;
            ais.enabled = ai->enabled;
            if (hooks.capture_ai_state) {
                hooks.capture_ai_state(e, ais);
            }
            snap.ai_agent = std::move(ais);
        }

        if (const auto* cl = world.get<ecs::ClothComponent>(e)) {
            SaveClothState cls{};
            cls.cols = cl->cols;
            cls.rows = cl->rows;
            cls.width = cl->width;
            cls.height = cl->height;
            cls.bottom_width = cl->bottom_width;
            cls.pin_mode = cl->pin_mode;
            cls.use_gpu_compute = cl->use_gpu_compute;
            cls.visible = cl->visible;
            cls.cast_shadows = cl->cast_shadows;
            cls.enabled = cl->enabled;
            if (hooks.capture_cloth_state) {
                hooks.capture_cloth_state(e, cls);
            }
            snap.cloth = std::move(cls);
        }

        if (const auto* hr = world.get<ecs::HairComponent>(e)) {
            SaveHairState hrs{};
            hrs.guide_strand_count = hr->guide_strand_count;
            hrs.points_per_strand = hr->points_per_strand;
            hrs.child_strands_per_guide = hr->child_strands_per_guide;
            hrs.spline_subdivisions = hr->spline_subdivisions;
            hrs.strand_length = hr->strand_length;
            hrs.use_gpu_compute = hr->use_gpu_compute;
            hrs.visible = hr->visible;
            hrs.cast_shadows = hr->cast_shadows;
            hrs.enabled = hr->enabled;
            if (hooks.capture_hair_state) {
                hooks.capture_hair_state(e, hrs);
            }
            snap.hair = std::move(hrs);
        }

        save.entities.push_back(std::move(snap));
    }

    if (ctx.base_scene_entity_ids) {
        for (const EntityId& bid : *ctx.base_scene_entity_ids) {
            if (bid.is_valid() && !used_ids.contains(bid)) {
                save.despawned_entities.push_back(bid);
            }
        }
    }

    if (hooks.capture_physics_manifolds) {
        hooks.capture_physics_manifolds(save.physics_manifolds);
    }

    canonicalize_save_copy(save);

    if (auto vst = validate_save_data(save); !vst) {
        return std::unexpected(vst.error());
    }
    if (auto rst = refresh_header_integrity(save); !rst) {
        return std::unexpected(rst.error());
    }
    return save;
}

Result<SaveRestoreResult> restore_save_state(const SaveGameData& save,
                                             ecs::World& world,
                                             EntityMap* entity_map,
                                             const SaveRestoreHooks& hooks) {
    // Strictly validate BEFORE mutating any live ECS/subsystem state.
    if (auto vst = validate_save_data(save); !vst) {
        return std::unexpected(vst.error());
    }

    SaveRestoreResult result{};

    // Index all currently live gameplay entities by EntityId.
    std::unordered_map<EntityId, ecs::Entity> live_by_id;
    std::unordered_set<uint64_t> seen_live;
    auto index_live = [&](ecs::Entity e) {
        if (!world.is_alive(e) || is_non_saveable_auxiliary_entity(world, e)) {
            return;
        }
        if (!seen_live.insert(e.packed()).second) {
            return;
        }
        bool had_explicit = false;
        const EntityId id = resolve_entity_persistent_id(world, e, had_explicit);
        if (id.is_valid()) {
            live_by_id.emplace(id, e);
        }
    };

    world.each<ecs::PersistentIdComponent>([&](ecs::Entity e, const ecs::PersistentIdComponent&) { index_live(e); });
    world.each<ecs::TransformComponent>([&](ecs::Entity e, const ecs::TransformComponent&) { index_live(e); });
    world.each<ecs::MeshRendererComponent>([&](ecs::Entity e, const ecs::MeshRendererComponent&) { index_live(e); });
    world.each<ecs::RigidBodyDescComponent>([&](ecs::Entity e, const ecs::RigidBodyDescComponent&) { index_live(e); });
    world.each<ecs::ColliderDescComponent>([&](ecs::Entity e, const ecs::ColliderDescComponent&) { index_live(e); });
    world.each<ecs::CharacterControllerComponent>([&](ecs::Entity e, const ecs::CharacterControllerComponent&) { index_live(e); });
    world.each<ecs::SkinnedMeshComponent>([&](ecs::Entity e, const ecs::SkinnedMeshComponent&) { index_live(e); });
    world.each<ecs::AudioSourceComponent>([&](ecs::Entity e, const ecs::AudioSourceComponent&) { index_live(e); });
    world.each<ecs::ParticleEmitterComponent>([&](ecs::Entity e, const ecs::ParticleEmitterComponent&) { index_live(e); });
    world.each<ecs::NavAgentComponent>([&](ecs::Entity e, const ecs::NavAgentComponent&) { index_live(e); });
    world.each<ecs::ScriptComponent>([&](ecs::Entity e, const ecs::ScriptComponent&) { index_live(e); });
    world.each<ecs::AiAgentComponent>([&](ecs::Entity e, const ecs::AiAgentComponent&) { index_live(e); });
    world.each<ecs::ClothComponent>([&](ecs::Entity e, const ecs::ClothComponent&) { index_live(e); });
    world.each<ecs::HairComponent>([&](ecs::Entity e, const ecs::HairComponent&) { index_live(e); });

    if (entity_map) {
        for (const auto& [eid, ent] : entity_map->by_id) {
            if (eid.is_valid() && world.is_alive(ent)) {
                live_by_id.emplace(eid, ent);
            }
        }
    }

    std::unordered_set<EntityId> keep_ids;
    keep_ids.reserve(save.entities.size());
    for (const SaveEntitySnapshot& se : save.entities) {
        keep_ids.insert(se.id);
    }

    std::unordered_set<EntityId> despawn_ids(
        save.despawned_entities.begin(), save.despawned_entities.end());

    // Capture a complete pre-restore rollback snapshot for EVERY surviving entity, hierarchy
    // relationship, and EntityMap BEFORE touching live ECS state. Entities in `to_despawn` are
    // NOT destroyed until all fallible restore hooks succeed, so every pre-existing entity retains
    // its exact `ecs::Entity{index, generation}` handle on rollback!
    struct EntityRollbackRecord {
        ecs::Entity entity = ecs::Entity::null();
        std::optional<ecs::PersistentIdComponent> pid;
        std::optional<ecs::NameComponent> name;
        std::optional<ecs::MeshRendererComponent> mesh_renderer;
        std::optional<ecs::TransformComponent> transform;
        std::optional<ecs::ColliderDescComponent> collider;
        std::optional<ecs::RigidBodyDescComponent> rigid_body;
        std::optional<ecs::CharacterControllerComponent> character_controller;
        std::optional<ecs::SkinnedMeshComponent> skinned_mesh;
        std::optional<ecs::AudioSourceComponent> audio_source;
        std::optional<ecs::ParticleEmitterComponent> particle_emitter;
        std::optional<ecs::NavAgentComponent> nav_agent;
        std::optional<ecs::ScriptComponent> script;
        std::optional<ecs::AiAgentComponent> ai_agent;
        std::optional<ecs::ClothComponent> cloth;
        std::optional<ecs::HairComponent> hair;
    };

    auto capture_entity_record = [&](ecs::Entity e) -> EntityRollbackRecord {
        EntityRollbackRecord rec{};
        rec.entity = e;
        if (const auto* c = world.get<ecs::PersistentIdComponent>(e)) rec.pid = *c;
        if (const auto* c = world.get<ecs::NameComponent>(e)) rec.name = *c;
        if (const auto* c = world.get<ecs::MeshRendererComponent>(e)) rec.mesh_renderer = *c;
        if (const auto* c = world.get<ecs::TransformComponent>(e)) rec.transform = *c;
        if (const auto* c = world.get<ecs::ColliderDescComponent>(e)) rec.collider = *c;
        if (const auto* c = world.get<ecs::RigidBodyDescComponent>(e)) rec.rigid_body = *c;
        if (const auto* c = world.get<ecs::CharacterControllerComponent>(e)) rec.character_controller = *c;
        if (const auto* c = world.get<ecs::SkinnedMeshComponent>(e)) rec.skinned_mesh = *c;
        if (const auto* c = world.get<ecs::AudioSourceComponent>(e)) rec.audio_source = *c;
        if (const auto* c = world.get<ecs::ParticleEmitterComponent>(e)) rec.particle_emitter = *c;
        if (const auto* c = world.get<ecs::NavAgentComponent>(e)) rec.nav_agent = *c;
        if (const auto* c = world.get<ecs::ScriptComponent>(e)) rec.script = *c;
        if (const auto* c = world.get<ecs::AiAgentComponent>(e)) rec.ai_agent = *c;
        if (const auto* c = world.get<ecs::ClothComponent>(e)) rec.cloth = *c;
        if (const auto* c = world.get<ecs::HairComponent>(e)) rec.hair = *c;
        return rec;
    };

    // Snapshot original hierarchy parent + ordered children across ALL live entities.
    std::unordered_set<uint64_t> orig_had_hierarchy;
    std::unordered_map<uint64_t, ecs::Entity> orig_parent_of;
    std::vector<std::pair<ecs::Entity, std::vector<ecs::Entity>>> orig_children_lists;
    world.each<ecs::HierarchyComponent>([&](ecs::Entity e, const ecs::HierarchyComponent& hc) {
        orig_had_hierarchy.insert(e.packed());
        if (hc.parent.is_valid() && world.is_alive(hc.parent)) {
            orig_parent_of.emplace(e.packed(), hc.parent);
        }
        if (hc.first_child.is_valid() && world.is_alive(hc.first_child)) {
            std::vector<ecs::Entity> kids;
            ecs::Entity cur = hc.first_child;
            uint32_t guard = 0u;
            while (cur.is_valid() && world.is_alive(cur) && guard < kMaxSaveEntities) {
                kids.push_back(cur);
                const auto* khc = world.get<ecs::HierarchyComponent>(cur);
                cur = khc ? khc->next_sibling : ecs::Entity::null();
                ++guard;
            }
            orig_children_lists.emplace_back(e, std::move(kids));
        }
    });

    std::optional<EntityMap> orig_entity_map;
    if (entity_map) {
        orig_entity_map = *entity_map;
    }

    // 1. Identify entities scheduled for despawn (deferred until commit so rollback keeps exact handles!).
    std::vector<std::pair<EntityId, ecs::Entity>> to_despawn;
    std::unordered_set<EntityId> despawn_scheduled;
    for (const auto& [lid, ent] : live_by_id) {
        if (despawn_ids.contains(lid) || !keep_ids.contains(lid)) {
            to_despawn.emplace_back(lid, ent);
            despawn_scheduled.insert(lid);
        }
    }

    // Temporarily hide despawn-scheduled entries from entity_map while restoring surviving/spawned entities.
    if (entity_map) {
        for (const auto& [lid, ent] : to_despawn) {
            entity_map->by_id.erase(lid);
            if (world.is_alive(ent)) {
                if (const auto* nc = world.get<ecs::NameComponent>(ent)) {
                    auto nit = entity_map->entities.find(std::string(nc->view()));
                    if (nit != entity_map->entities.end() && nit->second == ent) {
                        entity_map->entities.erase(nit);
                    }
                }
            }
        }
    }

    std::vector<EntityRollbackRecord> surviving_backups;
    surviving_backups.reserve(save.entities.size());
    std::vector<ecs::Entity> newly_spawned;

    auto restore_comp = [&]<typename T>(ecs::Entity e, const std::optional<T>& orig) {
        if (orig.has_value()) {
            world.add_component(e, *orig);
        } else if (world.has<T>(e)) {
            world.remove_component<T>(e);
        }
    };

    auto rollback_world = [&]() {
        // 1. Destroy every newly spawned entity (releasing any subsystem state attached during partial restore).
        for (ecs::Entity e : newly_spawned) {
            if (!world.is_alive(e)) {
                continue;
            }
            if (hooks.on_entity_despawning) {
                hooks.on_entity_despawning(e);
            }
            ecs::unlink_hierarchy(world, e);
            world.destroy_entity(e);
        }
        newly_spawned.clear();

        // 2. Clean any subsystem bindings transiently added during the aborted attempt, then
        //    restore all 15 saveable components on every touched surviving entity.
        for (const EntityRollbackRecord& rec : surviving_backups) {
            if (!world.is_alive(rec.entity)) {
                continue;
            }
            if (hooks.on_cleaning_stale_components) {
                SaveEntitySnapshot orig_presence{};
                if (rec.rigid_body) orig_presence.rigid_body = SaveRigidBodyState{};
                if (rec.collider) orig_presence.collider = SaveColliderState{};
                if (rec.audio_source) orig_presence.audio_source = SaveAudioState{};
                if (rec.skinned_mesh) orig_presence.skinned_mesh = SaveSkinnedState{};
                if (rec.ai_agent) orig_presence.ai_agent = SaveAiAgentState{};
                if (rec.script) orig_presence.script = SaveScriptState{};
                hooks.on_cleaning_stale_components(rec.entity, orig_presence);
            }
            restore_comp(rec.entity, rec.pid);
            restore_comp(rec.entity, rec.name);
            restore_comp(rec.entity, rec.mesh_renderer);
            restore_comp(rec.entity, rec.transform);
            restore_comp(rec.entity, rec.collider);
            restore_comp(rec.entity, rec.rigid_body);
            restore_comp(rec.entity, rec.character_controller);
            restore_comp(rec.entity, rec.skinned_mesh);
            restore_comp(rec.entity, rec.audio_source);
            restore_comp(rec.entity, rec.particle_emitter);
            restore_comp(rec.entity, rec.nav_agent);
            restore_comp(rec.entity, rec.script);
            restore_comp(rec.entity, rec.ai_agent);
            restore_comp(rec.entity, rec.cloth);
            restore_comp(rec.entity, rec.hair);
        }

        // 3. Restore exact original HierarchyComponent links (detach changed, then re-attach in original order).
        std::vector<ecs::Entity> with_hc;
        world.each<ecs::HierarchyComponent>([&](ecs::Entity e, const ecs::HierarchyComponent&) {
            with_hc.push_back(e);
        });
        for (ecs::Entity e : with_hc) {
            if (!world.is_alive(e)) continue;
            const auto* hc = world.get<ecs::HierarchyComponent>(e);
            if (hc && hc->parent.is_valid()) {
                ecs::attach_child(world, e, ecs::Entity::null());
            }
        }
        for (ecs::Entity e : with_hc) {
            if (!world.is_alive(e)) continue;
            if (!orig_had_hierarchy.contains(e.packed()) && world.has<ecs::HierarchyComponent>(e)) {
                world.remove_component<ecs::HierarchyComponent>(e);
            }
        }
        for (const auto& [parent, kids] : orig_children_lists) {
            if (!world.is_alive(parent)) continue;
            for (auto it = kids.rbegin(); it != kids.rend(); ++it) {
                if (world.is_alive(*it)) {
                    ecs::attach_child(world, *it, parent);
                }
            }
        }
        // Also ensure any child whose parent was recorded in orig_parent_of is linked cleanly.
        for (const auto& [child_packed, parent] : orig_parent_of) {
            const ecs::Entity child{
                static_cast<uint32_t>(child_packed & 0xFFFFFFFFULL),
                static_cast<uint32_t>(child_packed >> 32u)
            };
            if (!world.is_alive(child) || !world.is_alive(parent)) continue;
            const auto* hc = world.get<ecs::HierarchyComponent>(child);
            if (!hc || hc->parent != parent) {
                ecs::attach_child(world, child, parent);
            }
        }

        if (entity_map && orig_entity_map) {
            *entity_map = std::move(*orig_entity_map);
        }
        ecs::propagate_transforms(world);
    };

    // 2. Restore surviving entities in-place and spawn missing entities.
    std::unordered_map<EntityId, ecs::Entity> restored_by_id;
    restored_by_id.reserve(save.entities.size());

    for (const SaveEntitySnapshot& se : save.entities) {
        ecs::Entity target = ecs::Entity::null();
        if (auto it = live_by_id.find(se.id);
            it != live_by_id.end() && !despawn_scheduled.contains(se.id) && world.is_alive(it->second)) {
            target = it->second;
            surviving_backups.push_back(capture_entity_record(target));
            ++result.entities_restored;
        } else {
            target = world.create_entity();
            newly_spawned.push_back(target);
            world.add_component(target, ecs::PersistentIdComponent{se.id.hi, se.id.lo});
            ++result.entities_spawned;
        }

        if (!world.has<ecs::PersistentIdComponent>(target)) {
            world.add_component(target, ecs::PersistentIdComponent{se.id.hi, se.id.lo});
        } else {
            auto* pid = world.get<ecs::PersistentIdComponent>(target);
            pid->hi = se.id.hi;
            pid->lo = se.id.lo;
        }

        if (!se.name.empty()) {
            if (auto* nc = world.get<ecs::NameComponent>(target)) {
                nc->set_name(se.name);
            } else {
                ecs::NameComponent nc_new{};
                nc_new.set_name(se.name);
                world.add_component(target, nc_new);
            }
        }

        if (entity_map) {
            entity_map->by_id[se.id] = target;
            if (!se.name.empty()) {
                entity_map->entities[se.name] = target;
            }
        }
        restored_by_id.emplace(se.id, target);

        // Clean up and remove any stale post-save components absent from this snapshot.
        if (hooks.on_cleaning_stale_components) {
            hooks.on_cleaning_stale_components(target, se);
        }
        if (!se.has_mesh_renderer && world.has<ecs::MeshRendererComponent>(target)) {
            world.remove_component<ecs::MeshRendererComponent>(target);
        }
        if (!se.transform && world.has<ecs::TransformComponent>(target)) {
            world.remove_component<ecs::TransformComponent>(target);
        }
        if (!se.collider && world.has<ecs::ColliderDescComponent>(target)) {
            world.remove_component<ecs::ColliderDescComponent>(target);
        }
        if (!se.rigid_body && world.has<ecs::RigidBodyDescComponent>(target)) {
            world.remove_component<ecs::RigidBodyDescComponent>(target);
        }
        if (!se.character_controller && world.has<ecs::CharacterControllerComponent>(target)) {
            world.remove_component<ecs::CharacterControllerComponent>(target);
        }
        if (!se.skinned_mesh && world.has<ecs::SkinnedMeshComponent>(target)) {
            world.remove_component<ecs::SkinnedMeshComponent>(target);
        }
        if (!se.audio_source && world.has<ecs::AudioSourceComponent>(target)) {
            world.remove_component<ecs::AudioSourceComponent>(target);
        }
        if (!se.particle_emitter && world.has<ecs::ParticleEmitterComponent>(target)) {
            world.remove_component<ecs::ParticleEmitterComponent>(target);
        }
        if (!se.nav_agent && world.has<ecs::NavAgentComponent>(target)) {
            world.remove_component<ecs::NavAgentComponent>(target);
        }
        if (!se.script && world.has<ecs::ScriptComponent>(target)) {
            world.remove_component<ecs::ScriptComponent>(target);
        }
        if (!se.ai_agent && world.has<ecs::AiAgentComponent>(target)) {
            world.remove_component<ecs::AiAgentComponent>(target);
        }
        if (!se.cloth && world.has<ecs::ClothComponent>(target)) {
            world.remove_component<ecs::ClothComponent>(target);
        }
        if (!se.hair && world.has<ecs::HairComponent>(target)) {
            world.remove_component<ecs::HairComponent>(target);
        }

        if (se.has_mesh_renderer) {
            if (auto* mr = world.get<ecs::MeshRendererComponent>(target)) {
                if (se.mesh_asset_id != 0u) {
                    mr->mesh_asset_id = se.mesh_asset_id;
                }
                mr->visible = se.visible;
                mr->cast_shadows = se.cast_shadows;
            } else {
                ecs::MeshRendererComponent mr_new{};
                mr_new.mesh_asset_id = se.mesh_asset_id;
                mr_new.visible = se.visible;
                mr_new.cast_shadows = se.cast_shadows;
                world.add_component(target, mr_new);
            }
        }

        if (se.transform) {
            if (auto* tf = world.get<ecs::TransformComponent>(target)) {
                tf->position = se.transform->position;
                tf->rotation = se.transform->rotation;
                tf->scale = se.transform->scale;
                tf->dirty = true;
            } else {
                ecs::TransformComponent tf_new{};
                tf_new.position = se.transform->position;
                tf_new.rotation = se.transform->rotation;
                tf_new.scale = se.transform->scale;
                tf_new.dirty = true;
                world.add_component(target, tf_new);
            }
        }

        if (se.collider) {
            ecs::ColliderDescComponent col{};
            col.shape = se.collider->shape;
            col.half_extents = se.collider->half_extents;
            col.radius = se.collider->radius;
            col.half_height = se.collider->half_height;
            col.plane_normal = se.collider->plane_normal;
            col.plane_offset = se.collider->plane_offset;
            col.collision_layer = se.collider->collision_layer;
            col.collision_mask = se.collider->collision_mask;
            col.is_trigger = se.collider->is_trigger;
            col.enable_ccd = se.collider->enable_ccd;
            world.add_component(target, col);
        }

        if (se.rigid_body) {
            uint32_t preserved_handle = UINT32_MAX;
            if (const auto* existing_rb = world.get<ecs::RigidBodyDescComponent>(target)) {
                preserved_handle = existing_rb->body_handle;
            }
            ecs::RigidBodyDescComponent rb{};
            rb.type = se.rigid_body->type;
            rb.mass = se.rigid_body->mass;
            rb.restitution = se.rigid_body->restitution;
            rb.friction = se.rigid_body->friction;
            rb.linear_damping = se.rigid_body->linear_damping;
            rb.angular_damping = se.rigid_body->angular_damping;
            rb.linear_velocity = se.rigid_body->linear_velocity;
            rb.angular_velocity = se.rigid_body->angular_velocity;
            rb.body_handle = preserved_handle;
            world.add_component(target, rb);

            if (hooks.apply_physics_body) {
                hooks.apply_physics_body(
                    target,
                    se.transform ? &(*se.transform) : nullptr,
                    *se.rigid_body);
            }
        }

        if (se.character_controller) {
            ecs::CharacterControllerComponent cc{};
            if (const auto* prev_cc = world.get<ecs::CharacterControllerComponent>(target)) {
                cc = *prev_cc;
            }
            cc.radius = se.character_controller->radius;
            cc.half_height = se.character_controller->half_height;
            cc.max_slope_deg = se.character_controller->max_slope_deg;
            cc.step_height = se.character_controller->step_height;
            cc.skin_width = se.character_controller->skin_width;
            cc.collision_layer = se.character_controller->collision_layer;
            cc.collision_mask = se.character_controller->collision_mask;
            cc.velocity = se.character_controller->velocity;
            cc.ground_normal = se.character_controller->ground_normal;
            cc.grounded = se.character_controller->grounded;
            cc.hit_ceiling = se.character_controller->hit_ceiling;
            cc.hit_wall = se.character_controller->hit_wall;
            cc.stepped_up = se.character_controller->stepped_up;
            world.add_component(target, cc);
        }

        if (se.skinned_mesh) {
            ecs::SkinnedMeshComponent sk{};
            if (const auto* prev_sk = world.get<ecs::SkinnedMeshComponent>(target)) {
                sk = *prev_sk;
            }
            if (se.skinned_mesh->skeleton_asset_id != 0u) {
                sk.skeleton_asset_id = se.skinned_mesh->skeleton_asset_id;
            }
            sk.active_clip_index = se.skinned_mesh->active_clip_index;
            sk.time_sec = se.skinned_mesh->time_sec;
            sk.speed = se.skinned_mesh->speed;
            sk.playing = se.skinned_mesh->playing;
            sk.looping = se.skinned_mesh->looping;
            world.add_component(target, sk);

            if (hooks.restore_animation_state) {
                if (auto ast = hooks.restore_animation_state(target, *se.skinned_mesh); !ast) {
                    rollback_world();
                    return std::unexpected(ast.error());
                }
            }
        }

        if (se.audio_source) {
            ecs::AudioSourceComponent au{};
            if (const auto* prev_au = world.get<ecs::AudioSourceComponent>(target)) {
                au = *prev_au;
            }
            au.clip_id = se.audio_source->clip_id;
            au.volume = se.audio_source->volume;
            au.pitch = se.audio_source->pitch;
            au.min_distance = se.audio_source->min_distance;
            au.max_distance = se.audio_source->max_distance;
            au.looping = se.audio_source->looping;
            au.spatial = se.audio_source->spatial;
            au.playing = se.audio_source->playing;
            au.streamed = se.audio_source->streamed;
            world.add_component(target, au);

            if (hooks.restore_audio_state) {
                if (auto aust = hooks.restore_audio_state(target, *se.audio_source); !aust) {
                    rollback_world();
                    return std::unexpected(aust.error());
                }
            }
        }

        if (se.particle_emitter) {
            ecs::ParticleEmitterComponent pe{};
            if (const auto* prev_pe = world.get<ecs::ParticleEmitterComponent>(target)) {
                pe = *prev_pe;
            }
            pe.seed = se.particle_emitter->seed;
            pe.max_particles = se.particle_emitter->max_particles;
            pe.spawn_rate = se.particle_emitter->spawn_rate;
            pe.burst_count = se.particle_emitter->burst_count;
            pe.burst_interval = se.particle_emitter->burst_interval;
            pe.looping = se.particle_emitter->looping;
            pe.enabled = se.particle_emitter->enabled;
            world.add_component(target, pe);
        }

        if (se.nav_agent) {
            ecs::NavAgentComponent na{};
            if (const auto* prev_na = world.get<ecs::NavAgentComponent>(target)) {
                na = *prev_na;
            }
            na.radius = se.nav_agent->radius;
            na.height = se.nav_agent->height;
            na.max_speed = se.nav_agent->max_speed;
            na.max_acceleration = se.nav_agent->max_acceleration;
            na.target = se.nav_agent->target;
            na.has_target = se.nav_agent->has_target;
            na.enabled = se.nav_agent->enabled;
            world.add_component(target, na);
        }

        if (se.script) {
            if (hooks.restore_script_state) {
                if (auto sst = hooks.restore_script_state(target, *se.script); !sst) {
                    rollback_world();
                    return std::unexpected(sst.error());
                }
            } else {
                ecs::ScriptComponent sc{};
                if (const auto* prev_sc = world.get<ecs::ScriptComponent>(target)) {
                    sc = *prev_sc;
                }
                sc.script_id = se.script->script_id;
                sc.enabled = se.script->enabled;
                world.add_component(target, sc);
            }
        }

        if (se.ai_agent) {
            ecs::AiAgentComponent ai{};
            if (const auto* prev_ai = world.get<ecs::AiAgentComponent>(target)) {
                ai = *prev_ai;
            }
            ai.bt_asset_id = se.ai_agent->bt_asset_id;
            ai.sight_range = se.ai_agent->sight_range;
            ai.fov_deg = se.ai_agent->fov_deg;
            ai.eye_height = se.ai_agent->eye_height;
            ai.hearing_range = se.ai_agent->hearing_range;
            ai.hearing_threshold = se.ai_agent->hearing_threshold;
            ai.memory_duration_sec = se.ai_agent->memory_duration_sec;
            ai.los_collision_mask = se.ai_agent->los_collision_mask;
            ai.team_id = se.ai_agent->team_id;
            ai.patrol_a = se.ai_agent->patrol_a;
            ai.patrol_b = se.ai_agent->patrol_b;
            ai.has_patrol = se.ai_agent->has_patrol;
            ai.enabled = se.ai_agent->enabled;
            world.add_component(target, ai);
        }

        if (se.cloth) {
            ecs::ClothComponent cl{};
            if (const auto* prev_cl = world.get<ecs::ClothComponent>(target)) {
                cl = *prev_cl;
                if (cl.cols != se.cloth->cols || cl.rows != se.cloth->rows ||
                    cl.pin_mode != se.cloth->pin_mode) {
                    cl.cloth_sim.reset();
                }
            }
            cl.cols = se.cloth->cols;
            cl.rows = se.cloth->rows;
            cl.width = se.cloth->width;
            cl.height = se.cloth->height;
            cl.bottom_width = se.cloth->bottom_width;
            cl.pin_mode = se.cloth->pin_mode;
            cl.use_gpu_compute = se.cloth->use_gpu_compute;
            cl.visible = se.cloth->visible;
            cl.cast_shadows = se.cloth->cast_shadows;
            cl.enabled = se.cloth->enabled;
            ++cl.gpu_state_revision;
            world.add_component(target, std::move(cl));
        }

        if (se.hair) {
            ecs::HairComponent hr{};
            if (const auto* prev_hr = world.get<ecs::HairComponent>(target)) {
                hr = *prev_hr;
                if (hr.guide_strand_count != se.hair->guide_strand_count ||
                    hr.points_per_strand != se.hair->points_per_strand) {
                    hr.hair_sim.reset();
                }
            }
            hr.guide_strand_count = se.hair->guide_strand_count;
            hr.points_per_strand = se.hair->points_per_strand;
            hr.child_strands_per_guide = se.hair->child_strands_per_guide;
            hr.spline_subdivisions = se.hair->spline_subdivisions;
            hr.strand_length = se.hair->strand_length;
            hr.use_gpu_compute = se.hair->use_gpu_compute;
            hr.visible = se.hair->visible;
            hr.cast_shadows = se.hair->cast_shadows;
            hr.enabled = se.hair->enabled;
            ++hr.gpu_state_revision;
            world.add_component(target, std::move(hr));
        }
    }

    // 3. Reconcile parent-child HierarchyComponent links in two passes:
    //    Pass 3a detaches any entity whose parent changed (preserving its own children cleanly!).
    //    Pass 3b attaches entities to their saved parents (handles even inverted parent-child swaps).
    for (const SaveEntitySnapshot& se : save.entities) {
        const ecs::Entity child = restored_by_id.at(se.id);
        ecs::Entity desired_parent = ecs::Entity::null();
        if (se.parent_id.is_valid()) {
            if (auto pit = restored_by_id.find(se.parent_id); pit != restored_by_id.end()) {
                desired_parent = pit->second;
            }
        }
        const auto* cur_hc = world.get<ecs::HierarchyComponent>(child);
        const ecs::Entity cur_parent = cur_hc ? cur_hc->parent : ecs::Entity::null();
        if (cur_parent != desired_parent && cur_parent.is_valid()) {
            ecs::attach_child(world, child, ecs::Entity::null());
        }
    }
    for (const SaveEntitySnapshot& se : save.entities) {
        if (!se.parent_id.is_valid()) {
            continue;
        }
        const ecs::Entity child = restored_by_id.at(se.id);
        auto pit = restored_by_id.find(se.parent_id);
        if (pit == restored_by_id.end()) {
            continue;
        }
        const ecs::Entity desired_parent = pit->second;
        const auto* cur_hc = world.get<ecs::HierarchyComponent>(child);
        const ecs::Entity cur_parent = cur_hc ? cur_hc->parent : ecs::Entity::null();
        if (cur_parent != desired_parent) {
            ecs::attach_child(world, child, desired_parent);
        }
    }

    ecs::propagate_transforms(world);

    // 4. Restore AI, Cloth, Hair, and physics manifold runtime state now that all entities & hierarchies exist.
    if (hooks.restore_ai_state) {
        for (const SaveEntitySnapshot& se : save.entities) {
            if (!se.ai_agent) continue;
            auto it = restored_by_id.find(se.id);
            if (it != restored_by_id.end()) {
                if (auto st = hooks.restore_ai_state(it->second, *se.ai_agent); !st) {
                    rollback_world();
                    return std::unexpected(st.error());
                }
            }
        }
    }
    if (hooks.restore_cloth_state) {
        for (const SaveEntitySnapshot& se : save.entities) {
            if (!se.cloth) continue;
            auto it = restored_by_id.find(se.id);
            if (it != restored_by_id.end()) {
                if (auto st = hooks.restore_cloth_state(it->second, *se.cloth); !st) {
                    rollback_world();
                    return std::unexpected(st.error());
                }
            }
        }
    }
    if (hooks.restore_hair_state) {
        for (const SaveEntitySnapshot& se : save.entities) {
            if (!se.hair) continue;
            auto it = restored_by_id.find(se.id);
            if (it != restored_by_id.end()) {
                if (auto st = hooks.restore_hair_state(it->second, *se.hair); !st) {
                    rollback_world();
                    return std::unexpected(st.error());
                }
            }
        }
    }
    if (hooks.restore_physics_manifolds) {
        if (auto st = hooks.restore_physics_manifolds(save.physics_manifolds); !st) {
            rollback_world();
            return std::unexpected(st.error());
        }
    }

    // 5. Commit point (infallible): despawn entities destroyed before save or spawned after save.
    for (const auto& [lid, ent] : to_despawn) {
        if (!world.is_alive(ent)) {
            continue;
        }
        if (hooks.on_entity_despawning) {
            hooks.on_entity_despawning(ent);
        }
        if (entity_map) {
            auto bit = entity_map->by_id.find(lid);
            if (bit != entity_map->by_id.end() && bit->second == ent) {
                entity_map->by_id.erase(bit);
            }
            if (const auto* nc = world.get<ecs::NameComponent>(ent)) {
                auto nit = entity_map->entities.find(std::string(nc->view()));
                if (nit != entity_map->entities.end() && nit->second == ent) {
                    entity_map->entities.erase(nit);
                }
            }
        }
        ecs::unlink_hierarchy(world, ent);
        world.destroy_entity(ent);
        ++result.entities_despawned;
    }

    return result;
}

// --- Atomic File Persistence & Backup Rotation ---

std::filesystem::path save_backup_path(const std::filesystem::path& primary_path) {
    std::filesystem::path bak = primary_path;
    bak += ".bak";
    return bak;
}

Result<SaveWriteResult> write_save_file(const std::filesystem::path& path,
                                        const SaveGameData& data,
                                        SaveFormat format,
                                        bool rotate_backup) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Save file path is empty"));
    }
    {
        std::error_code dir_ec;
        if (std::filesystem::is_directory(path, dir_ec)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Save file path points to a directory: " + path.string()));
        }
    }

    // 1. Validate and serialize completely in memory BEFORE touching disk.
    SaveHeader final_header{};
    SceneVector<uint8_t> out_bytes;
    if (format == SaveFormat::Binary) {
        auto bres = serialize_save_binary(data, &final_header);
        if (!bres) {
            return std::unexpected(bres.error());
        }
        out_bytes.assign(bres->begin(), bres->end());
    } else {
        auto jres = serialize_save_json(data, 2, &final_header);
        if (!jres) {
            return std::unexpected(jres.error());
        }
        const auto* ptr = reinterpret_cast<const uint8_t*>(jres->data());
        out_bytes.assign(ptr, ptr + jres->size());
    }

    // 2. Atomic backup rotation (`slot -> slot.bak`) preserving primary intact throughout!
    bool rotated = false;
    std::error_code ec;
    if (rotate_backup && std::filesystem::exists(path, ec) &&
        std::filesystem::is_regular_file(path, ec)) {
        const uint64_t existing_size = std::filesystem::file_size(path, ec);
        if (!ec && existing_size <= (kSaveHeaderBytes + kMaxSavePayloadBytes * 4ULL)) {
            std::ifstream prev_ifs(path, std::ios::binary);
            if (!prev_ifs.is_open()) {
                return std::unexpected(make_error(
                    ErrorCode::IoError, "Failed to read existing save for backup rotation: " + path.string()));
            }
            SceneVector<uint8_t> prev_bytes(static_cast<size_t>(existing_size));
            if (existing_size > 0u) {
                prev_ifs.read(reinterpret_cast<char*>(prev_bytes.data()),
                              static_cast<std::streamsize>(existing_size));
                if (static_cast<uint64_t>(prev_ifs.gcount()) != existing_size) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError, "Short read during save backup rotation: " + path.string()));
                }
            }
            prev_ifs.close();

            const std::filesystem::path bak = save_backup_path(path);
            if (auto bst = write_bytes_atomic_file(
                    bak, std::span<const uint8_t>(prev_bytes.data(), prev_bytes.size())); !bst) {
                return std::unexpected(bst.error());
            }
            rotated = true;
        }
    }

    // 3. Atomically replace primary save file.
    if (auto wst = write_bytes_atomic_file(
            path, std::span<const uint8_t>(out_bytes.data(), out_bytes.size())); !wst) {
        return std::unexpected(wst.error());
    }

    return SaveWriteResult{
        .bytes_written = out_bytes.size(),
        .header = final_header,
        .rotated_backup = rotated
    };
}

Result<SaveGameData> load_save_file(const std::filesystem::path& path,
                                    const SaveMigrationRegistry* migrators,
                                    std::optional<SaveFormat> format_hint) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Save file path is empty"));
    }

    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || !std::filesystem::is_regular_file(path, ec)) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Save file not found: " + path.string()));
    }

    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to stat save file '" + path.string() + "': " + ec.message()));
    }
    if (fsize == 0u) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Save file is empty: " + path.string()));
    }
    const uint64_t max_file_bytes = kSaveHeaderBytes + (kMaxSavePayloadBytes * 4ULL);
    if (fsize > max_file_bytes) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Save file exceeds maximum allowed file size: " + path.string()));
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to open save file: " + path.string()));
    }
    SceneVector<uint8_t> raw(static_cast<size_t>(fsize));
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsize));
    if (static_cast<uint64_t>(ifs.gcount()) != fsize) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Short read while loading save file: " + path.string()));
    }

    SaveFormat fmt = SaveFormat::Binary;
    if (format_hint.has_value()) {
        fmt = *format_hint;
    } else if (raw.size() >= 4u && std::memcmp(raw.data(), kSaveMagic, 4u) == 0) {
        fmt = SaveFormat::Binary;
    } else {
        size_t first_non_ws = 0u;
        while (first_non_ws < raw.size() &&
               (raw[first_non_ws] == ' ' || raw[first_non_ws] == '\t' ||
                raw[first_non_ws] == '\r' || raw[first_non_ws] == '\n')) {
            ++first_non_ws;
        }
        if (first_non_ws < raw.size() && raw[first_non_ws] == '{') {
            fmt = SaveFormat::Json;
        } else if (path.extension() == ".json") {
            fmt = SaveFormat::Json;
        } else {
            fmt = SaveFormat::Binary;
        }
    }

    if (fmt == SaveFormat::Json) {
        return deserialize_save_json(
            std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size()),
            migrators);
    }
    return deserialize_save_binary(
        std::span<const uint8_t>(raw.data(), raw.size()),
        migrators);
}

Result<SaveFallbackLoadResult> load_save_file_with_fallback(
    const std::filesystem::path& path,
    const SaveMigrationRegistry* migrators,
    std::optional<SaveFormat> format_hint) {
    auto primary = load_save_file(path, migrators, format_hint);
    if (primary) {
        return SaveFallbackLoadResult{
            .data = std::move(*primary),
            .used_backup = false,
            .primary_error = {}
        };
    }

    const Error primary_err = primary.error();
    // Do NOT silently swallow Unsupported future-version saves unless backup is explicitly valid;
    // wait: if primary is Unsupported (newer version) or ParseError/IoError/NotFound, still check
    // backup only when primary is corrupt/missing/unreadable (ParseError, IoError, NotFound).
    if (primary_err.code != ErrorCode::ParseError &&
        primary_err.code != ErrorCode::IoError &&
        primary_err.code != ErrorCode::NotFound) {
        return std::unexpected(primary_err);
    }

    const std::filesystem::path bak_path = save_backup_path(path);
    std::error_code ec;
    if (!std::filesystem::exists(bak_path, ec) || !std::filesystem::is_regular_file(bak_path, ec)) {
        return std::unexpected(primary_err);
    }

    auto backup = load_save_file(bak_path, migrators, format_hint);
    if (!backup) {
        return std::unexpected(make_error(
            primary_err.code,
            "Primary save failed (" + primary_err.message +
                ") and backup '" + bak_path.string() + "' failed (" + backup.error().message + ")"));
    }

    return SaveFallbackLoadResult{
        .data = std::move(*backup),
        .used_backup = true,
        .primary_error = primary_err.message
    };
}

} // namespace stratum::scene
