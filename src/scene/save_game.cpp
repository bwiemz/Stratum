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
        return tracked_container_alloc<T>(bytes, align, MemoryTag::Scene);
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_container_free(p, n * sizeof(T), MemoryTag::Scene);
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
constexpr uint32_t kDeterminismExtSectionTag = 0x32544544u; // "DET2"

constexpr uint8_t kDet2EntBitCc      = 1u << 0;
constexpr uint8_t kDet2EntBitSkin    = 1u << 1;
constexpr uint8_t kDet2EntBitAudio   = 1u << 2;
constexpr uint8_t kDet2EntBitScript  = 1u << 3;
constexpr uint8_t kDet2EntBitAi      = 1u << 4;
constexpr uint8_t kDet2EntBitAdvAnim = 1u << 5;
constexpr uint8_t kDet2EntValidMask  = 0x3Fu;

// DET2 top-level trailing extension feature flags (det2_ver >= 3)
constexpr uint32_t kDet2FeatBitV2Sequence     = 1u << 0;
constexpr uint32_t kDet2FeatBitWorldOrigin    = 1u << 1;
constexpr uint32_t kDet2FeatBitDestructionEnv = 1u << 2;
constexpr uint32_t kDet2FeatBitVfxGraphs      = 1u << 3;
constexpr uint32_t kDet2FeatValidMask         = 0x0Fu;

constexpr uint32_t kMaxSaveAdvAnimJoints = 256u;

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

[[nodiscard]] bool is_finite_f4(Float4 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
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

void write_f4_le(SceneVector<uint8_t>& out, Float4 v) {
    write_f32_le(out, v.x);
    write_f32_le(out, v.y);
    write_f32_le(out, v.z);
    write_f32_le(out, v.w);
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

    [[nodiscard]] bool read_f4_le(Float4& out) noexcept {
        return read_f32_le(out.x) && read_f32_le(out.y) && read_f32_le(out.z) && read_f32_le(out.w);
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

[[nodiscard]] bool has_skinned_det2_ext(const SaveSkinnedState& sk) noexcept {
    if (sk.anim_graph.has_value() || sk.state_machine.has_value() || sk.use_state_machine ||
        !sk.morph_weights.empty() || !sk.morph_overrides.empty() ||
        sk.has_root_motion_state || !sk.two_bone_iks.empty() || !sk.fabrik_iks.empty()) {
        return true;
    }
    for (const SaveAnimLayerState& lyr : sk.layers) {
        if (lyr.state_machine.has_value()) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool has_adv_anim_det2_ext(const SaveSkinnedState& sk) noexcept {
    if (!sk.advanced_anim.has_value()) return false;
    const auto& adv = *sk.advanced_anim;
    return adv.motion_matcher.has_value() || adv.inertializer.has_value() ||
           adv.foot_placement.has_value() || !adv.aim_iks.empty() || !adv.hand_iks.empty() ||
           adv.graph_motion_matcher.has_value() || adv.graph_inertializer.has_value() ||
           adv.graph_foot_placement.has_value() || !adv.graph_aim_iks.empty() || !adv.graph_hand_iks.empty() ||
           adv.control_rig.has_value() || adv.motion_warper.has_value();
}

[[nodiscard]] uint8_t entity_det2_mask(const SaveEntitySnapshot& ent) noexcept {
    uint8_t mask = 0u;
    if (ent.character_controller && ent.character_controller->has_extended_cc_state) {
        mask |= kDet2EntBitCc;
    }
    if (ent.skinned_mesh && has_skinned_det2_ext(*ent.skinned_mesh)) {
        mask |= kDet2EntBitSkin;
    }
    if (ent.audio_source && ent.audio_source->has_extended_audio_state) {
        mask |= kDet2EntBitAudio;
    }
    if (ent.script && ent.script->has_extended_vm_state) {
        mask |= kDet2EntBitScript;
    }
    if (ent.ai_agent && ent.ai_agent->has_facing) {
        mask |= kDet2EntBitAi;
    }
    if (ent.skinned_mesh && has_adv_anim_det2_ext(*ent.skinned_mesh)) {
        mask |= kDet2EntBitAdvAnim;
    }
    return mask;
}

[[nodiscard]] bool has_v2_sequence_extensions(const SaveGameData& data) noexcept {
    return data.meta.active_sequence.has_value() && data.meta.active_sequence->has_v2_state();
}

[[nodiscard]] bool has_world_origin_extension(const SaveGameData& data) noexcept {
    return data.meta.world_origin.has_value() && !data.meta.world_origin->is_default();
}

[[nodiscard]] bool has_destruction_env_extension(const SaveGameData& data) noexcept {
    return data.destruction_env.has_value() && !data.destruction_env->is_empty();
}

[[nodiscard]] bool has_vfx_graphs_extension(const SaveGameData& data) noexcept {
    return data.particles.has_value() && !data.particles->vfx_graphs.empty();
}

[[nodiscard]] bool has_determinism_extensions(const SaveGameData& data) noexcept {
    if (data.meta.prefab_spawn_seq != 0ULL ||
        data.meta.physics_rng_state != 0ULL ||
        data.meta.ai_rng_state != 0ULL ||
        data.meta.script_rng_state != 0ULL ||
        has_v2_sequence_extensions(data) ||
        has_world_origin_extension(data) ||
        has_destruction_env_extension(data) ||
        has_vfx_graphs_extension(data) ||
        !data.physics_active_pairs.empty() ||
        !data.physics_joints.empty() ||
        data.particles.has_value() ||
        data.crowd.has_value() ||
        data.input_buffer.has_value() ||
        !data.ai_pending_sounds.empty() ||
        !data.script_pending_events.empty() ||
        !data.plugin_states.empty()) {
        return true;
    }
    for (const SaveEntitySnapshot& ent : data.entities) {
        if (entity_det2_mask(ent) != 0u) {
            return true;
        }
    }
    return false;
}

void write_anim_sm_le(SceneVector<uint8_t>& out, const SaveAnimSmState& sm) {
    write_u32_le(out, sm.current_state);
    write_f32_le(out, sm.current_time);
    write_u8(out, sm.in_transition ? 1u : 0u);
    write_u32_le(out, sm.next_state);
    write_f32_le(out, sm.next_time);
    write_f32_le(out, sm.transition_duration);
    write_f32_le(out, sm.transition_elapsed);
    write_u32_le(out, static_cast<uint32_t>(sm.params.size()));
    for (const SaveAnimSmParam& p : sm.params) {
        write_string_le(out, p.name);
        write_u8(out, p.type);
        write_u8(out, p.bool_val ? 1u : 0u);
        write_f32_le(out, p.float_val);
        write_u8(out, p.trigger_pending ? 1u : 0u);
    }
}

bool read_anim_sm_le(ByteReader& r, SaveAnimSmState& sm) {
    uint32_t pcnt = 0u;
    if (!r.read_u32_le(sm.current_state) ||
        !r.read_f32_le(sm.current_time) ||
        !r.read_bool(sm.in_transition) ||
        !r.read_u32_le(sm.next_state) ||
        !r.read_f32_le(sm.next_time) ||
        !r.read_f32_le(sm.transition_duration) ||
        !r.read_f32_le(sm.transition_elapsed) ||
        !r.read_u32_le(pcnt) ||
        pcnt > kMaxSaveAnimParams ||
        !r.has_at_least(pcnt, 11u)) {
        return false;
    }
    sm.params.resize(pcnt);
    for (uint32_t i = 0u; i < pcnt; ++i) {
        SaveAnimSmParam& p = sm.params[i];
        if (!r.read_string_le(p.name) ||
            !r.read_u8(p.type) || p.type > 2u ||
            !r.read_bool(p.bool_val) ||
            !r.read_f32_le(p.float_val) ||
            !r.read_bool(p.trigger_pending)) {
            return false;
        }
    }
    return true;
}

void write_particle_burst_le(SceneVector<uint8_t>& out, const SaveParticleBurst& b) {
    write_u32_le(out, b.count);
    write_u8(out, b.has_override_pos ? 1u : 0u);
    write_f3_le(out, b.override_pos);
}

bool read_particle_burst_le(ByteReader& r, SaveParticleBurst& b) {
    return r.read_u32_le(b.count) &&
           r.read_bool(b.has_override_pos) &&
           r.read_f3_le(b.override_pos);
}

// --- Rank 8 Advanced Animation Binary DET2 Codec (strict bounds on every count!) ---

void write_motion_matcher_le(SceneVector<uint8_t>& out, const SaveMotionMatcherState& m) {
    write_u8(out, m.enabled ? 1u : 0u);
    write_f32_le(out, m.blend_weight);
    write_u32_le(out, m.current_clip_index);
    write_u32_le(out, m.current_db_frame_index);
    write_f32_le(out, m.current_time_sec);
    write_u8(out, m.current_looping ? 1u : 0u);
    write_u8(out, m.current_left_planted ? 1u : 0u);
    write_u8(out, m.current_right_planted ? 1u : 0u);
    write_f32_le(out, m.time_since_last_search);
    write_f32_le(out, m.search_interval_sec);
    write_f32_le(out, m.continue_cost_bias);
    write_u32_le(out, m.required_tag_mask);
    write_u32_le(out, m.allowed_tag_mask);
    write_f3_le(out, m.desired_velocity_world);
    write_f3_le(out, m.desired_facing_world);
    write_f32_le(out, m.weight_traj_pos);
    write_f32_le(out, m.weight_traj_dir);
    write_f32_le(out, m.weight_pose_pos);
    write_f32_le(out, m.weight_pose_vel);
    write_f32_le(out, m.weight_hip_vel);
    write_u8(out, m.use_inertialization ? 1u : 0u);
    write_f32_le(out, m.inertialize_half_life_sec);
    write_u32_le(out, m.total_searches);
    write_u32_le(out, m.total_cuts);
    write_f32_le(out, m.last_search_cost);
    write_f32_le(out, m.last_pruned_ratio);
    write_f32_le(out, m.pred_vel_xz.x); write_f32_le(out, m.pred_vel_xz.y);
    write_f32_le(out, m.pred_acc_xz.x); write_f32_le(out, m.pred_acc_xz.y);
    write_f32_le(out, m.pred_facing_yaw);
    write_f32_le(out, m.pred_yaw_vel);
    write_f32_le(out, m.pred_vel_half_life);
    write_f32_le(out, m.pred_facing_half_life);
    write_u8(out, m.foot_lock_enabled ? 1u : 0u);
    write_u32_le(out, m.fl_left_hip); write_u32_le(out, m.fl_left_knee); write_u32_le(out, m.fl_left_ankle);
    write_u32_le(out, m.fl_right_hip); write_u32_le(out, m.fl_right_knee); write_u32_le(out, m.fl_right_ankle);
    write_f3_le(out, m.fl_left_pole); write_f3_le(out, m.fl_right_pole);
    write_f32_le(out, m.fl_unlock_blend_sec); write_f32_le(out, m.fl_max_stretch_m);
    auto write_ch = [&](const SaveFootLockChannel& ch) {
        write_u8(out, ch.locked ? 1u : 0u);
        write_u8(out, ch.prev_planted ? 1u : 0u);
        write_f3_le(out, ch.locked_world_pos);
        write_f32_le(out, ch.lock_weight);
        write_f32_le(out, ch.last_skate_m);
    };
    write_ch(m.fl_left);
    write_ch(m.fl_right);
    write_f32_le(out, m.fl_max_skate_m);
    write_u32_le(out, m.fl_engagements);
}

bool read_motion_matcher_le(ByteReader& r, SaveMotionMatcherState& m) {
    auto read_ch = [&](SaveFootLockChannel& ch) {
        return r.read_bool(ch.locked) &&
               r.read_bool(ch.prev_planted) &&
               r.read_f3_le(ch.locked_world_pos) &&
               r.read_f32_le(ch.lock_weight) &&
               r.read_f32_le(ch.last_skate_m);
    };
    return r.read_bool(m.enabled) &&
           r.read_f32_le(m.blend_weight) &&
           r.read_u32_le(m.current_clip_index) &&
           r.read_u32_le(m.current_db_frame_index) &&
           r.read_f32_le(m.current_time_sec) &&
           r.read_bool(m.current_looping) &&
           r.read_bool(m.current_left_planted) &&
           r.read_bool(m.current_right_planted) &&
           r.read_f32_le(m.time_since_last_search) &&
           r.read_f32_le(m.search_interval_sec) &&
           r.read_f32_le(m.continue_cost_bias) &&
           r.read_u32_le(m.required_tag_mask) &&
           r.read_u32_le(m.allowed_tag_mask) &&
           r.read_f3_le(m.desired_velocity_world) &&
           r.read_f3_le(m.desired_facing_world) &&
           r.read_f32_le(m.weight_traj_pos) &&
           r.read_f32_le(m.weight_traj_dir) &&
           r.read_f32_le(m.weight_pose_pos) &&
           r.read_f32_le(m.weight_pose_vel) &&
           r.read_f32_le(m.weight_hip_vel) &&
           r.read_bool(m.use_inertialization) &&
           r.read_f32_le(m.inertialize_half_life_sec) &&
           r.read_u32_le(m.total_searches) &&
           r.read_u32_le(m.total_cuts) &&
           r.read_f32_le(m.last_search_cost) &&
           r.read_f32_le(m.last_pruned_ratio) &&
           r.read_f32_le(m.pred_vel_xz.x) && r.read_f32_le(m.pred_vel_xz.y) &&
           r.read_f32_le(m.pred_acc_xz.x) && r.read_f32_le(m.pred_acc_xz.y) &&
           r.read_f32_le(m.pred_facing_yaw) &&
           r.read_f32_le(m.pred_yaw_vel) &&
           r.read_f32_le(m.pred_vel_half_life) &&
           r.read_f32_le(m.pred_facing_half_life) &&
           r.read_bool(m.foot_lock_enabled) &&
           r.read_u32_le(m.fl_left_hip) && r.read_u32_le(m.fl_left_knee) && r.read_u32_le(m.fl_left_ankle) &&
           r.read_u32_le(m.fl_right_hip) && r.read_u32_le(m.fl_right_knee) && r.read_u32_le(m.fl_right_ankle) &&
           r.read_f3_le(m.fl_left_pole) && r.read_f3_le(m.fl_right_pole) &&
           r.read_f32_le(m.fl_unlock_blend_sec) && r.read_f32_le(m.fl_max_stretch_m) &&
           read_ch(m.fl_left) &&
           read_ch(m.fl_right) &&
           r.read_f32_le(m.fl_max_skate_m) &&
           r.read_u32_le(m.fl_engagements);
}

void write_inertializer_le(SceneVector<uint8_t>& out, const SaveInertializerState& in) {
    write_u8(out, in.enabled ? 1u : 0u);
    write_u8(out, in.mode);
    write_f32_le(out, in.half_life_sec);
    write_f32_le(out, in.duration_sec);
    write_f32_le(out, in.elapsed_sec);
    write_u8(out, in.active ? 1u : 0u);
    write_u8(out, in.has_prev_pose ? 1u : 0u);
    write_f32_le(out, in.prev_dt);
    write_u32_le(out, in.cut_count);
    write_u32_le(out, static_cast<uint32_t>(in.offsets.size()));
    for (const auto& o : in.offsets) {
        write_f3_le(out, o.pos); write_f3_le(out, o.pos_vel);
        write_f3_le(out, o.rot_vec); write_f3_le(out, o.rot_vel);
        write_f3_le(out, o.scale); write_f3_le(out, o.scale_vel);
        write_f3_le(out, o.pos_x0); write_f3_le(out, o.pos_v0);
        write_f3_le(out, o.rot_x0); write_f3_le(out, o.rot_v0);
        write_f3_le(out, o.scale_x0); write_f3_le(out, o.scale_v0);
    }
    write_u32_le(out, static_cast<uint32_t>(in.prev_output_pose.size()));
    for (const auto& p : in.prev_output_pose) {
        write_f3_le(out, p.position);
        write_quat_le(out, p.rotation);
        write_f3_le(out, p.scale);
    }
    write_u32_le(out, static_cast<uint32_t>(in.prev_output_vel.size()));
    for (const auto& v : in.prev_output_vel) {
        write_f3_le(out, v.linear_vel);
        write_f3_le(out, v.angular_vel);
        write_f3_le(out, v.scale_vel);
    }
}

bool read_inertializer_le(ByteReader& r, SaveInertializerState& in) {
    uint32_t ocnt = 0u, pcnt = 0u, vcnt = 0u;
    if (!r.read_bool(in.enabled) ||
        !r.read_u8(in.mode) || in.mode > 1u ||
        !r.read_f32_le(in.half_life_sec) ||
        !r.read_f32_le(in.duration_sec) ||
        !r.read_f32_le(in.elapsed_sec) ||
        !r.read_bool(in.active) ||
        !r.read_bool(in.has_prev_pose) ||
        !r.read_f32_le(in.prev_dt) ||
        !r.read_u32_le(in.cut_count) ||
        !r.read_u32_le(ocnt) || ocnt > kMaxSaveAdvAnimJoints ||
        !r.has_at_least(ocnt, 144u)) {
        return false;
    }
    in.offsets.resize(ocnt);
    for (uint32_t i = 0u; i < ocnt; ++i) {
        auto& o = in.offsets[i];
        if (!r.read_f3_le(o.pos) || !r.read_f3_le(o.pos_vel) ||
            !r.read_f3_le(o.rot_vec) || !r.read_f3_le(o.rot_vel) ||
            !r.read_f3_le(o.scale) || !r.read_f3_le(o.scale_vel) ||
            !r.read_f3_le(o.pos_x0) || !r.read_f3_le(o.pos_v0) ||
            !r.read_f3_le(o.rot_x0) || !r.read_f3_le(o.rot_v0) ||
            !r.read_f3_le(o.scale_x0) || !r.read_f3_le(o.scale_v0)) {
            return false;
        }
    }
    if (!r.read_u32_le(pcnt) || pcnt > kMaxSaveAdvAnimJoints || !r.has_at_least(pcnt, 40u)) {
        return false;
    }
    in.prev_output_pose.resize(pcnt);
    for (uint32_t i = 0u; i < pcnt; ++i) {
        if (!r.read_f3_le(in.prev_output_pose[i].position) ||
            !r.read_quat_le(in.prev_output_pose[i].rotation) ||
            !r.read_f3_le(in.prev_output_pose[i].scale)) {
            return false;
        }
    }
    if (!r.read_u32_le(vcnt) || vcnt > kMaxSaveAdvAnimJoints || !r.has_at_least(vcnt, 36u)) {
        return false;
    }
    in.prev_output_vel.resize(vcnt);
    for (uint32_t i = 0u; i < vcnt; ++i) {
        if (!r.read_f3_le(in.prev_output_vel[i].linear_vel) ||
            !r.read_f3_le(in.prev_output_vel[i].angular_vel) ||
            !r.read_f3_le(in.prev_output_vel[i].scale_vel)) {
            return false;
        }
    }
    return true;
}

void write_foot_placement_le(SceneVector<uint8_t>& out, const SaveFootPlacementState& fp) {
    write_u8(out, fp.enabled ? 1u : 0u);
    write_u32_le(out, fp.pelvis_joint);
    write_u32_le(out, fp.left_hip_joint); write_u32_le(out, fp.left_knee_joint); write_u32_le(out, fp.left_ankle_joint);
    write_u32_le(out, fp.right_hip_joint); write_u32_le(out, fp.right_knee_joint); write_u32_le(out, fp.right_ankle_joint);
    write_f3_le(out, fp.left_knee_pole_local); write_f3_le(out, fp.right_knee_pole_local);
    write_f32_le(out, fp.foot_height_offset); write_f32_le(out, fp.ray_start_height); write_f32_le(out, fp.ray_length);
    write_f32_le(out, fp.max_step_up); write_f32_le(out, fp.max_step_down);
    write_f32_le(out, fp.pelvis_half_life_sec); write_f32_le(out, fp.foot_offset_half_life_sec);
    write_f32_le(out, fp.ankle_align_half_life_sec);
    write_f32_le(out, fp.max_ankle_pitch_deg); write_f32_le(out, fp.max_ankle_roll_deg); write_f32_le(out, fp.weight);
    write_f32_le(out, fp.pelvis_offset_y); write_f32_le(out, fp.pelvis_offset_vel_y);
    write_f32_le(out, fp.left_foot_offset_y); write_f32_le(out, fp.left_foot_vel_y);
    write_f32_le(out, fp.right_foot_offset_y); write_f32_le(out, fp.right_foot_vel_y);
    write_f3_le(out, fp.left_ground_normal); write_f3_le(out, fp.right_ground_normal);
    write_f32_le(out, fp.left_ankle_pitch_rad); write_f32_le(out, fp.left_ankle_pitch_vel);
    write_f32_le(out, fp.left_ankle_roll_rad); write_f32_le(out, fp.left_ankle_roll_vel);
    write_f32_le(out, fp.right_ankle_pitch_rad); write_f32_le(out, fp.right_ankle_pitch_vel);
    write_f32_le(out, fp.right_ankle_roll_rad); write_f32_le(out, fp.right_ankle_roll_vel);
    write_u8(out, fp.left_grounded ? 1u : 0u);
    write_u8(out, fp.right_grounded ? 1u : 0u);
}

bool read_foot_placement_le(ByteReader& r, SaveFootPlacementState& fp) {
    return r.read_bool(fp.enabled) &&
           r.read_u32_le(fp.pelvis_joint) &&
           r.read_u32_le(fp.left_hip_joint) && r.read_u32_le(fp.left_knee_joint) && r.read_u32_le(fp.left_ankle_joint) &&
           r.read_u32_le(fp.right_hip_joint) && r.read_u32_le(fp.right_knee_joint) && r.read_u32_le(fp.right_ankle_joint) &&
           r.read_f3_le(fp.left_knee_pole_local) && r.read_f3_le(fp.right_knee_pole_local) &&
           r.read_f32_le(fp.foot_height_offset) && r.read_f32_le(fp.ray_start_height) && r.read_f32_le(fp.ray_length) &&
           r.read_f32_le(fp.max_step_up) && r.read_f32_le(fp.max_step_down) &&
           r.read_f32_le(fp.pelvis_half_life_sec) && r.read_f32_le(fp.foot_offset_half_life_sec) &&
           r.read_f32_le(fp.ankle_align_half_life_sec) &&
           r.read_f32_le(fp.max_ankle_pitch_deg) && r.read_f32_le(fp.max_ankle_roll_deg) && r.read_f32_le(fp.weight) &&
           r.read_f32_le(fp.pelvis_offset_y) && r.read_f32_le(fp.pelvis_offset_vel_y) &&
           r.read_f32_le(fp.left_foot_offset_y) && r.read_f32_le(fp.left_foot_vel_y) &&
           r.read_f32_le(fp.right_foot_offset_y) && r.read_f32_le(fp.right_foot_vel_y) &&
           r.read_f3_le(fp.left_ground_normal) && r.read_f3_le(fp.right_ground_normal) &&
           r.read_f32_le(fp.left_ankle_pitch_rad) && r.read_f32_le(fp.left_ankle_pitch_vel) &&
           r.read_f32_le(fp.left_ankle_roll_rad) && r.read_f32_le(fp.left_ankle_roll_vel) &&
           r.read_f32_le(fp.right_ankle_pitch_rad) && r.read_f32_le(fp.right_ankle_pitch_vel) &&
           r.read_f32_le(fp.right_ankle_roll_rad) && r.read_f32_le(fp.right_ankle_roll_vel) &&
           r.read_bool(fp.left_grounded) && r.read_bool(fp.right_grounded);
}

void write_aim_ik_le(SceneVector<uint8_t>& out, const SaveAimIkEntry& a) {
    write_u8(out, a.enabled ? 1u : 0u);
    write_u32_le(out, static_cast<uint32_t>(a.chain_joints.size()));
    for (uint32_t j : a.chain_joints) write_u32_le(out, j);
    write_u32_le(out, static_cast<uint32_t>(a.bone_weights.size()));
    for (float w : a.bone_weights) write_f32_le(out, w);
    write_f3_le(out, a.local_aim_axis); write_f3_le(out, a.local_up_axis); write_f3_le(out, a.target_world_pos);
    write_f32_le(out, a.max_yaw_deg); write_f32_le(out, a.max_pitch_deg); write_f32_le(out, a.deadzone_deg);
    write_f32_le(out, a.behind_fade_start_deg); write_f32_le(out, a.behind_fade_end_deg);
    write_f32_le(out, a.half_life_sec); write_f32_le(out, a.weight);
    write_f32_le(out, a.current_yaw_rad); write_f32_le(out, a.yaw_vel_rad);
    write_f32_le(out, a.current_pitch_rad); write_f32_le(out, a.pitch_vel_rad);
    write_f32_le(out, a.effective_weight);
}

bool read_aim_ik_le(ByteReader& r, SaveAimIkEntry& a) {
    uint32_t jcnt = 0u, wcnt = 0u;
    if (!r.read_bool(a.enabled) ||
        !r.read_u32_le(jcnt) || jcnt > kMaxSaveAdvAnimJoints || !r.has_at_least(jcnt, 4u)) {
        return false;
    }
    a.chain_joints.resize(jcnt);
    for (uint32_t i = 0u; i < jcnt; ++i) {
        if (!r.read_u32_le(a.chain_joints[i])) return false;
    }
    if (!r.read_u32_le(wcnt) || wcnt > kMaxSaveAdvAnimJoints || !r.has_at_least(wcnt, 4u)) {
        return false;
    }
    a.bone_weights.resize(wcnt);
    for (uint32_t i = 0u; i < wcnt; ++i) {
        if (!r.read_f32_le(a.bone_weights[i])) return false;
    }
    return r.read_f3_le(a.local_aim_axis) && r.read_f3_le(a.local_up_axis) && r.read_f3_le(a.target_world_pos) &&
           r.read_f32_le(a.max_yaw_deg) && r.read_f32_le(a.max_pitch_deg) && r.read_f32_le(a.deadzone_deg) &&
           r.read_f32_le(a.behind_fade_start_deg) && r.read_f32_le(a.behind_fade_end_deg) &&
           r.read_f32_le(a.half_life_sec) && r.read_f32_le(a.weight) &&
           r.read_f32_le(a.current_yaw_rad) && r.read_f32_le(a.yaw_vel_rad) &&
           r.read_f32_le(a.current_pitch_rad) && r.read_f32_le(a.pitch_vel_rad) &&
           r.read_f32_le(a.effective_weight);
}

void write_hand_ik_le(SceneVector<uint8_t>& out, const SaveHandIkEntry& h) {
    write_u8(out, h.enabled ? 1u : 0u);
    write_u32_le(out, h.shoulder_joint); write_u32_le(out, h.elbow_joint);
    write_u32_le(out, h.wrist_joint); write_u32_le(out, h.clavicle_joint);
    write_f3_le(out, h.target_world_pos); write_quat_le(out, h.target_world_rot);
    write_u8(out, h.align_wrist_rotation ? 1u : 0u);
    write_f3_le(out, h.elbow_pole_local);
    write_entity_id_le(out, h.target_entity_id);
    write_f3_le(out, h.target_socket_local_pos); write_quat_le(out, h.target_socket_local_rot);
    write_f32_le(out, h.max_reach_ratio); write_f32_le(out, h.engage_blend_sec); write_f32_le(out, h.release_blend_sec);
    write_u8(out, h.engage ? 1u : 0u);
    write_f32_le(out, h.weight);
    write_f32_le(out, h.blend_alpha);
    write_f3_le(out, h.last_resolved_world_pos); write_quat_le(out, h.last_resolved_world_rot);
    write_f32_le(out, h.last_final_error);
    write_u8(out, h.clamped ? 1u : 0u);
}

bool read_hand_ik_le(ByteReader& r, SaveHandIkEntry& h) {
    return r.read_bool(h.enabled) &&
           r.read_u32_le(h.shoulder_joint) && r.read_u32_le(h.elbow_joint) &&
           r.read_u32_le(h.wrist_joint) && r.read_u32_le(h.clavicle_joint) &&
           r.read_f3_le(h.target_world_pos) && r.read_quat_le(h.target_world_rot) &&
           r.read_bool(h.align_wrist_rotation) &&
           r.read_f3_le(h.elbow_pole_local) &&
           r.read_entity_id_le(h.target_entity_id) &&
           r.read_f3_le(h.target_socket_local_pos) && r.read_quat_le(h.target_socket_local_rot) &&
           r.read_f32_le(h.max_reach_ratio) && r.read_f32_le(h.engage_blend_sec) && r.read_f32_le(h.release_blend_sec) &&
           r.read_bool(h.engage) &&
           r.read_f32_le(h.weight) &&
           r.read_f32_le(h.blend_alpha) &&
           r.read_f3_le(h.last_resolved_world_pos) && r.read_quat_le(h.last_resolved_world_rot) &&
           r.read_f32_le(h.last_final_error) &&
           r.read_bool(h.clamped);
}

constexpr uint32_t kMaxSaveControlRigNodes = 256u;

void write_control_rig_le(SceneVector<uint8_t>& out, const SaveControlRigState& cr) {
    write_u64_le(out, cr.graph_hash);
    write_u8(out, cr.enabled ? 1u : 0u);
    write_u32_le(out, static_cast<uint32_t>(cr.springs.size()));
    for (const SaveControlRigSpringState& s : cr.springs) {
        write_u32_le(out, s.node_id);
        write_u8(out, s.initialized ? 1u : 0u);
        write_f3_le(out, s.tip_pos);
        write_f3_le(out, s.tip_vel);
        write_f3_le(out, s.last_anchor_pos);
        write_u64_le(out, s.accum_ticks);
        write_u64_le(out, s.step_count);
    }
    write_u32_le(out, static_cast<uint32_t>(cr.aims.size()));
    for (const SaveControlRigAimState& a : cr.aims) {
        write_u32_le(out, a.node_id);
        write_u8(out, a.initialized ? 1u : 0u);
        write_f32_le(out, a.current_yaw_rad);
        write_f32_le(out, a.current_pitch_rad);
    }
    write_u32_le(out, static_cast<uint32_t>(cr.overrides.size()));
    for (const SaveControlRigOverride& ov : cr.overrides) {
        write_u32_le(out, ov.node_id);
        uint8_t omask = 0u;
        if (ov.has_target_pos) omask |= (1u << 0);
        if (ov.has_pole_vector) omask |= (1u << 1);
        if (ov.has_weight) omask |= (1u << 2);
        if (ov.has_floor_height) omask |= (1u << 3);
        write_u8(out, omask);
        if (ov.has_target_pos) write_f3_le(out, ov.target_pos);
        if (ov.has_pole_vector) write_f3_le(out, ov.pole_vector);
        if (ov.has_weight) write_f32_le(out, ov.weight);
        if (ov.has_floor_height) write_f32_le(out, ov.floor_height);
    }
}

bool read_control_rig_le(ByteReader& r, SaveControlRigState& cr) {
    if (!r.read_u64_le(cr.graph_hash) || !r.read_bool(cr.enabled)) return false;
    uint32_t n_springs = 0u;
    if (!r.read_u32_le(n_springs) || n_springs > kMaxSaveControlRigNodes || !r.has_at_least(n_springs, 57u)) return false;
    cr.springs.resize(n_springs);
    for (uint32_t i = 0u; i < n_springs; ++i) {
        auto& s = cr.springs[i];
        if (!r.read_u32_le(s.node_id) || !r.read_bool(s.initialized) ||
            !r.read_f3_le(s.tip_pos) || !r.read_f3_le(s.tip_vel) || !r.read_f3_le(s.last_anchor_pos) ||
            !r.read_u64_le(s.accum_ticks) || !r.read_u64_le(s.step_count)) {
            return false;
        }
    }
    uint32_t n_aims = 0u;
    if (!r.read_u32_le(n_aims) || n_aims > kMaxSaveControlRigNodes || !r.has_at_least(n_aims, 13u)) return false;
    cr.aims.resize(n_aims);
    for (uint32_t i = 0u; i < n_aims; ++i) {
        auto& a = cr.aims[i];
        if (!r.read_u32_le(a.node_id) || !r.read_bool(a.initialized) ||
            !r.read_f32_le(a.current_yaw_rad) || !r.read_f32_le(a.current_pitch_rad)) {
            return false;
        }
    }
    uint32_t n_ov = 0u;
    if (!r.read_u32_le(n_ov) || n_ov > kMaxSaveControlRigNodes || !r.has_at_least(n_ov, 5u)) return false;
    cr.overrides.resize(n_ov);
    for (uint32_t i = 0u; i < n_ov; ++i) {
        auto& ov = cr.overrides[i];
        uint8_t omask = 0u;
        if (!r.read_u32_le(ov.node_id) || !r.read_u8(omask) || (omask & ~0x0Fu) != 0u) return false;
        ov.has_target_pos = (omask & (1u << 0)) != 0u;
        ov.has_pole_vector = (omask & (1u << 1)) != 0u;
        ov.has_weight = (omask & (1u << 2)) != 0u;
        ov.has_floor_height = (omask & (1u << 3)) != 0u;
        if (ov.has_target_pos && !r.read_f3_le(ov.target_pos)) return false;
        if (ov.has_pole_vector && !r.read_f3_le(ov.pole_vector)) return false;
        if (ov.has_weight && !r.read_f32_le(ov.weight)) return false;
        if (ov.has_floor_height && !r.read_f32_le(ov.floor_height)) return false;
    }
    return true;
}

constexpr uint32_t kMaxSaveMotionWarpWindows = 64u;
constexpr uint32_t kMaxSaveMotionWarpTargets = 32u;
constexpr uint32_t kMaxSaveMotionWarpNameBytes = 128u;

void write_motion_warper_le(SceneVector<uint8_t>& out, const SaveMotionWarpState& mw) {
    write_u64_le(out, mw.track_hash);
    uint8_t mwflags = 0u;
    if (mw.enabled) mwflags |= (1u << 0);
    if (mw.active) mwflags |= (1u << 1);
    if (mw.auto_warp_root_motion) mwflags |= (1u << 2);
    if (mw.has_last_hand_ik) mwflags |= (1u << 3);
    write_u8(out, mwflags);
    write_u32_le(out, mw.active_window_index);
    write_f32_le(out, mw.current_time_sec);
    write_f32_le(out, mw.prev_time_sec);
    write_u32_le(out, mw.ticks_in_window);
    write_u32_le(out, mw.completed_warps);
    write_u32_le(out, mw.obstructed_warps);
    write_u8(out, mw.last_status);
    write_u8(out, mw.last_collision_status);
    write_f3_le(out, mw.window_start_pos);
    write_quat_le(out, mw.window_start_rot);
    write_f3_le(out, mw.last_resolved_target_pos);
    write_quat_le(out, mw.last_resolved_target_rot);
    write_f3_le(out, mw.last_warped_delta_pos);
    write_quat_le(out, mw.last_warped_delta_rot);
    write_f3_le(out, mw.accumulated_warp_offset);
    write_f3_le(out, mw.last_hand_ik_world_pos);
    write_u32_le(out, static_cast<uint32_t>(mw.targets.size()));
    for (const SaveMotionWarpTarget& t : mw.targets) {
        write_string_le(out, t.name);
        write_f3_le(out, t.position);
        write_quat_le(out, t.rotation);
        write_entity_id_le(out, t.follow_entity_id);
        write_f3_le(out, t.local_offset);
        write_quat_le(out, t.local_rot_offset);
        uint8_t tflags = 0u;
        if (t.offset_in_target_space) tflags |= (1u << 0);
        if (t.use_approach_offset) tflags |= (1u << 1);
        if (t.has_facing_pos) tflags |= (1u << 2);
        if (t.has_hand_ik_anchor) tflags |= (1u << 3);
        if (t.active) tflags |= (1u << 4);
        write_u8(out, tflags);
        write_f32_le(out, t.approach_distance);
        write_f3_le(out, t.facing_pos);
        write_f3_le(out, t.hand_ik_world_pos);
    }
}

bool read_motion_warper_le(ByteReader& r, SaveMotionWarpState& mw) {
    uint8_t mwflags = 0u;
    if (!r.read_u64_le(mw.track_hash) || !r.read_u8(mwflags) || (mwflags & ~0x0Fu) != 0u) return false;
    mw.enabled = (mwflags & (1u << 0)) != 0u;
    mw.active = (mwflags & (1u << 1)) != 0u;
    mw.auto_warp_root_motion = (mwflags & (1u << 2)) != 0u;
    mw.has_last_hand_ik = (mwflags & (1u << 3)) != 0u;
    if (!r.read_u32_le(mw.active_window_index) ||
        !r.read_f32_le(mw.current_time_sec) ||
        !r.read_f32_le(mw.prev_time_sec) ||
        !r.read_u32_le(mw.ticks_in_window) ||
        !r.read_u32_le(mw.completed_warps) ||
        !r.read_u32_le(mw.obstructed_warps) ||
        !r.read_u8(mw.last_status) ||
        !r.read_u8(mw.last_collision_status) ||
        mw.last_status > 4u || mw.last_collision_status > 4u ||
        !r.read_f3_le(mw.window_start_pos) ||
        !r.read_quat_le(mw.window_start_rot) ||
        !r.read_f3_le(mw.last_resolved_target_pos) ||
        !r.read_quat_le(mw.last_resolved_target_rot) ||
        !r.read_f3_le(mw.last_warped_delta_pos) ||
        !r.read_quat_le(mw.last_warped_delta_rot) ||
        !r.read_f3_le(mw.accumulated_warp_offset) ||
        !r.read_f3_le(mw.last_hand_ik_world_pos)) {
        return false;
    }
    uint32_t n_targets = 0u;
    if (!r.read_u32_le(n_targets) || n_targets > kMaxSaveMotionWarpTargets || !r.has_at_least(n_targets, 105u)) {
        return false;
    }
    mw.targets.resize(n_targets);
    for (uint32_t i = 0u; i < n_targets; ++i) {
        SaveMotionWarpTarget& t = mw.targets[i];
        uint8_t tflags = 0u;
        if (!r.read_string_le(t.name, kMaxSaveMotionWarpNameBytes) || t.name.empty() ||
            !r.read_f3_le(t.position) ||
            !r.read_quat_le(t.rotation) ||
            !r.read_entity_id_le(t.follow_entity_id) ||
            !r.read_f3_le(t.local_offset) ||
            !r.read_quat_le(t.local_rot_offset) ||
            !r.read_u8(tflags) || (tflags & ~0x1Fu) != 0u ||
            !r.read_f32_le(t.approach_distance) ||
            !r.read_f3_le(t.facing_pos) ||
            !r.read_f3_le(t.hand_ik_world_pos)) {
            return false;
        }
        t.offset_in_target_space = (tflags & (1u << 0)) != 0u;
        t.use_approach_offset = (tflags & (1u << 1)) != 0u;
        t.has_facing_pos = (tflags & (1u << 2)) != 0u;
        t.has_hand_ik_anchor = (tflags & (1u << 3)) != 0u;
        t.active = (tflags & (1u << 4)) != 0u;
    }
    return true;
}

void write_adv_anim_le(SceneVector<uint8_t>& out, const SaveAdvancedAnimState& adv) {
    uint16_t flags = 0u;
    if (adv.motion_matcher) flags |= (1u << 0);
    if (adv.inertializer) flags |= (1u << 1);
    if (adv.foot_placement) flags |= (1u << 2);
    if (!adv.aim_iks.empty()) flags |= (1u << 3);
    if (!adv.hand_iks.empty()) flags |= (1u << 4);
    if (adv.graph_motion_matcher) flags |= (1u << 5);
    if (adv.graph_inertializer) flags |= (1u << 6);
    if (adv.graph_foot_placement) flags |= (1u << 7);
    if (!adv.graph_aim_iks.empty()) flags |= (1u << 8);
    if (!adv.graph_hand_iks.empty()) flags |= (1u << 9);
    if (adv.control_rig) flags |= (1u << 10);
    if (adv.motion_warper) flags |= (1u << 11);
    write_u16_le(out, flags);
    if (adv.motion_matcher) write_motion_matcher_le(out, *adv.motion_matcher);
    if (adv.inertializer) write_inertializer_le(out, *adv.inertializer);
    if (adv.foot_placement) write_foot_placement_le(out, *adv.foot_placement);
    if (!adv.aim_iks.empty()) {
        write_u32_le(out, static_cast<uint32_t>(adv.aim_iks.size()));
        for (const auto& a : adv.aim_iks) write_aim_ik_le(out, a);
    }
    if (!adv.hand_iks.empty()) {
        write_u32_le(out, static_cast<uint32_t>(adv.hand_iks.size()));
        for (const auto& h : adv.hand_iks) write_hand_ik_le(out, h);
    }
    if (adv.graph_motion_matcher) write_motion_matcher_le(out, *adv.graph_motion_matcher);
    if (adv.graph_inertializer) write_inertializer_le(out, *adv.graph_inertializer);
    if (adv.graph_foot_placement) write_foot_placement_le(out, *adv.graph_foot_placement);
    if (!adv.graph_aim_iks.empty()) {
        write_u32_le(out, static_cast<uint32_t>(adv.graph_aim_iks.size()));
        for (const auto& a : adv.graph_aim_iks) write_aim_ik_le(out, a);
    }
    if (!adv.graph_hand_iks.empty()) {
        write_u32_le(out, static_cast<uint32_t>(adv.graph_hand_iks.size()));
        for (const auto& h : adv.graph_hand_iks) write_hand_ik_le(out, h);
    }
    if (adv.control_rig) {
        write_control_rig_le(out, *adv.control_rig);
    }
    if (adv.motion_warper) {
        write_motion_warper_le(out, *adv.motion_warper);
    }
}

bool read_adv_anim_le(ByteReader& r, SaveAdvancedAnimState& adv) {
    uint16_t flags = 0u;
    if (!r.read_u16_le(flags) || (flags & ~0x0FFFu) != 0u) return false;
    if ((flags & (1u << 0)) != 0u) {
        SaveMotionMatcherState m{};
        if (!read_motion_matcher_le(r, m)) return false;
        adv.motion_matcher = m;
    }
    if ((flags & (1u << 1)) != 0u) {
        SaveInertializerState in{};
        if (!read_inertializer_le(r, in)) return false;
        adv.inertializer = std::move(in);
    }
    if ((flags & (1u << 2)) != 0u) {
        SaveFootPlacementState fp{};
        if (!read_foot_placement_le(r, fp)) return false;
        adv.foot_placement = fp;
    }
    if ((flags & (1u << 3)) != 0u) {
        uint32_t cnt = 0u;
        if (!r.read_u32_le(cnt) || cnt > kMaxSaveAnimIks || !r.has_at_least(cnt, 93u)) return false;
        adv.aim_iks.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (!read_aim_ik_le(r, adv.aim_iks[i])) return false;
        }
    }
    if ((flags & (1u << 4)) != 0u) {
        uint32_t cnt = 0u;
        if (!r.read_u32_le(cnt) || cnt > kMaxSaveAnimIks || !r.has_at_least(cnt, 150u)) return false;
        adv.hand_iks.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (!read_hand_ik_le(r, adv.hand_iks[i])) return false;
        }
    }
    if ((flags & (1u << 5)) != 0u) {
        SaveMotionMatcherState m{};
        if (!read_motion_matcher_le(r, m)) return false;
        adv.graph_motion_matcher = m;
    }
    if ((flags & (1u << 6)) != 0u) {
        SaveInertializerState in{};
        if (!read_inertializer_le(r, in)) return false;
        adv.graph_inertializer = std::move(in);
    }
    if ((flags & (1u << 7)) != 0u) {
        SaveFootPlacementState fp{};
        if (!read_foot_placement_le(r, fp)) return false;
        adv.graph_foot_placement = fp;
    }
    if ((flags & (1u << 8)) != 0u) {
        uint32_t cnt = 0u;
        if (!r.read_u32_le(cnt) || cnt > kMaxSaveAnimIks || !r.has_at_least(cnt, 93u)) return false;
        adv.graph_aim_iks.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (!read_aim_ik_le(r, adv.graph_aim_iks[i])) return false;
        }
    }
    if ((flags & (1u << 9)) != 0u) {
        uint32_t cnt = 0u;
        if (!r.read_u32_le(cnt) || cnt > kMaxSaveAnimIks || !r.has_at_least(cnt, 150u)) return false;
        adv.graph_hand_iks.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (!read_hand_ik_le(r, adv.graph_hand_iks[i])) return false;
        }
    }
    if ((flags & (1u << 10)) != 0u) {
        SaveControlRigState cr{};
        if (!read_control_rig_le(r, cr)) return false;
        adv.control_rig = std::move(cr);
    }
    if ((flags & (1u << 11)) != 0u) {
        SaveMotionWarpState mw{};
        if (!read_motion_warper_le(r, mw)) return false;
        adv.motion_warper = std::move(mw);
    }
    return true;
}

void canonicalize_f3(Float3& v) noexcept {
    v.x = canonical_f32(v.x); v.y = canonical_f32(v.y); v.z = canonical_f32(v.z);
}
void canonicalize_quat(Quat& q) noexcept {
    q.x = canonical_f32(q.x); q.y = canonical_f32(q.y); q.z = canonical_f32(q.z); q.w = canonical_f32(q.w);
}

void canonicalize_motion_matcher(SaveMotionMatcherState& m) noexcept {
    m.blend_weight = canonical_f32(m.blend_weight);
    m.current_time_sec = canonical_f32(m.current_time_sec);
    m.time_since_last_search = canonical_f32(m.time_since_last_search);
    m.search_interval_sec = canonical_f32(m.search_interval_sec);
    m.continue_cost_bias = canonical_f32(m.continue_cost_bias);
    canonicalize_f3(m.desired_velocity_world); canonicalize_f3(m.desired_facing_world);
    m.weight_traj_pos = canonical_f32(m.weight_traj_pos); m.weight_traj_dir = canonical_f32(m.weight_traj_dir);
    m.weight_pose_pos = canonical_f32(m.weight_pose_pos); m.weight_pose_vel = canonical_f32(m.weight_pose_vel);
    m.weight_hip_vel = canonical_f32(m.weight_hip_vel);
    m.inertialize_half_life_sec = canonical_f32(m.inertialize_half_life_sec);
    m.last_search_cost = canonical_f32(m.last_search_cost); m.last_pruned_ratio = canonical_f32(m.last_pruned_ratio);
    m.pred_vel_xz.x = canonical_f32(m.pred_vel_xz.x); m.pred_vel_xz.y = canonical_f32(m.pred_vel_xz.y);
    m.pred_acc_xz.x = canonical_f32(m.pred_acc_xz.x); m.pred_acc_xz.y = canonical_f32(m.pred_acc_xz.y);
    m.pred_facing_yaw = canonical_f32(m.pred_facing_yaw); m.pred_yaw_vel = canonical_f32(m.pred_yaw_vel);
    m.pred_vel_half_life = canonical_f32(m.pred_vel_half_life); m.pred_facing_half_life = canonical_f32(m.pred_facing_half_life);
    canonicalize_f3(m.fl_left_pole); canonicalize_f3(m.fl_right_pole);
    m.fl_unlock_blend_sec = canonical_f32(m.fl_unlock_blend_sec); m.fl_max_stretch_m = canonical_f32(m.fl_max_stretch_m);
    canonicalize_f3(m.fl_left.locked_world_pos); m.fl_left.lock_weight = canonical_f32(m.fl_left.lock_weight); m.fl_left.last_skate_m = canonical_f32(m.fl_left.last_skate_m);
    canonicalize_f3(m.fl_right.locked_world_pos); m.fl_right.lock_weight = canonical_f32(m.fl_right.lock_weight); m.fl_right.last_skate_m = canonical_f32(m.fl_right.last_skate_m);
    m.fl_max_skate_m = canonical_f32(m.fl_max_skate_m);
}

void canonicalize_inertializer(SaveInertializerState& in) noexcept {
    in.half_life_sec = canonical_f32(in.half_life_sec);
    in.duration_sec = canonical_f32(in.duration_sec);
    in.elapsed_sec = canonical_f32(in.elapsed_sec);
    in.prev_dt = canonical_f32(in.prev_dt);
    for (auto& o : in.offsets) {
        canonicalize_f3(o.pos); canonicalize_f3(o.pos_vel);
        canonicalize_f3(o.rot_vec); canonicalize_f3(o.rot_vel);
        canonicalize_f3(o.scale); canonicalize_f3(o.scale_vel);
        canonicalize_f3(o.pos_x0); canonicalize_f3(o.pos_v0);
        canonicalize_f3(o.rot_x0); canonicalize_f3(o.rot_v0);
        canonicalize_f3(o.scale_x0); canonicalize_f3(o.scale_v0);
    }
    for (auto& p : in.prev_output_pose) {
        canonicalize_f3(p.position); canonicalize_quat(p.rotation); canonicalize_f3(p.scale);
    }
    for (auto& v : in.prev_output_vel) {
        canonicalize_f3(v.linear_vel); canonicalize_f3(v.angular_vel); canonicalize_f3(v.scale_vel);
    }
}

void canonicalize_foot_placement(SaveFootPlacementState& fp) noexcept {
    canonicalize_f3(fp.left_knee_pole_local); canonicalize_f3(fp.right_knee_pole_local);
    fp.foot_height_offset = canonical_f32(fp.foot_height_offset);
    fp.ray_start_height = canonical_f32(fp.ray_start_height);
    fp.ray_length = canonical_f32(fp.ray_length);
    fp.max_step_up = canonical_f32(fp.max_step_up); fp.max_step_down = canonical_f32(fp.max_step_down);
    fp.pelvis_half_life_sec = canonical_f32(fp.pelvis_half_life_sec);
    fp.foot_offset_half_life_sec = canonical_f32(fp.foot_offset_half_life_sec);
    fp.ankle_align_half_life_sec = canonical_f32(fp.ankle_align_half_life_sec);
    fp.max_ankle_pitch_deg = canonical_f32(fp.max_ankle_pitch_deg);
    fp.max_ankle_roll_deg = canonical_f32(fp.max_ankle_roll_deg);
    fp.weight = canonical_f32(fp.weight);
    fp.pelvis_offset_y = canonical_f32(fp.pelvis_offset_y); fp.pelvis_offset_vel_y = canonical_f32(fp.pelvis_offset_vel_y);
    fp.left_foot_offset_y = canonical_f32(fp.left_foot_offset_y); fp.left_foot_vel_y = canonical_f32(fp.left_foot_vel_y);
    fp.right_foot_offset_y = canonical_f32(fp.right_foot_offset_y); fp.right_foot_vel_y = canonical_f32(fp.right_foot_vel_y);
    canonicalize_f3(fp.left_ground_normal); canonicalize_f3(fp.right_ground_normal);
    fp.left_ankle_pitch_rad = canonical_f32(fp.left_ankle_pitch_rad); fp.left_ankle_pitch_vel = canonical_f32(fp.left_ankle_pitch_vel);
    fp.left_ankle_roll_rad = canonical_f32(fp.left_ankle_roll_rad); fp.left_ankle_roll_vel = canonical_f32(fp.left_ankle_roll_vel);
    fp.right_ankle_pitch_rad = canonical_f32(fp.right_ankle_pitch_rad); fp.right_ankle_pitch_vel = canonical_f32(fp.right_ankle_pitch_vel);
    fp.right_ankle_roll_rad = canonical_f32(fp.right_ankle_roll_rad); fp.right_ankle_roll_vel = canonical_f32(fp.right_ankle_roll_vel);
}

void canonicalize_aim_ik(SaveAimIkEntry& a) noexcept {
    for (float& w : a.bone_weights) w = canonical_f32(w);
    canonicalize_f3(a.local_aim_axis); canonicalize_f3(a.local_up_axis); canonicalize_f3(a.target_world_pos);
    a.max_yaw_deg = canonical_f32(a.max_yaw_deg); a.max_pitch_deg = canonical_f32(a.max_pitch_deg);
    a.deadzone_deg = canonical_f32(a.deadzone_deg);
    a.behind_fade_start_deg = canonical_f32(a.behind_fade_start_deg); a.behind_fade_end_deg = canonical_f32(a.behind_fade_end_deg);
    a.half_life_sec = canonical_f32(a.half_life_sec); a.weight = canonical_f32(a.weight);
    a.current_yaw_rad = canonical_f32(a.current_yaw_rad); a.yaw_vel_rad = canonical_f32(a.yaw_vel_rad);
    a.current_pitch_rad = canonical_f32(a.current_pitch_rad); a.pitch_vel_rad = canonical_f32(a.pitch_vel_rad);
    a.effective_weight = canonical_f32(a.effective_weight);
}

void canonicalize_hand_ik(SaveHandIkEntry& h) noexcept {
    canonicalize_f3(h.target_world_pos); canonicalize_quat(h.target_world_rot);
    canonicalize_f3(h.elbow_pole_local);
    canonicalize_f3(h.target_socket_local_pos); canonicalize_quat(h.target_socket_local_rot);
    h.max_reach_ratio = canonical_f32(h.max_reach_ratio);
    h.engage_blend_sec = canonical_f32(h.engage_blend_sec); h.release_blend_sec = canonical_f32(h.release_blend_sec);
    h.weight = canonical_f32(h.weight); h.blend_alpha = canonical_f32(h.blend_alpha);
    canonicalize_f3(h.last_resolved_world_pos); canonicalize_quat(h.last_resolved_world_rot);
    h.last_final_error = canonical_f32(h.last_final_error);
}

void canonicalize_control_rig(SaveControlRigState& cr) noexcept {
    for (auto& s : cr.springs) {
        canonicalize_f3(s.tip_pos);
        canonicalize_f3(s.tip_vel);
        canonicalize_f3(s.last_anchor_pos);
    }
    for (auto& a : cr.aims) {
        a.current_yaw_rad = canonical_f32(a.current_yaw_rad);
        a.current_pitch_rad = canonical_f32(a.current_pitch_rad);
    }
    for (auto& ov : cr.overrides) {
        canonicalize_f3(ov.target_pos);
        canonicalize_f3(ov.pole_vector);
        ov.weight = canonical_f32(ov.weight);
        ov.floor_height = canonical_f32(ov.floor_height);
    }
}

void canonicalize_motion_warper(SaveMotionWarpState& mw) noexcept {
    mw.current_time_sec = canonical_f32(mw.current_time_sec);
    mw.prev_time_sec = canonical_f32(mw.prev_time_sec);
    canonicalize_f3(mw.window_start_pos);
    canonicalize_quat(mw.window_start_rot);
    canonicalize_f3(mw.last_resolved_target_pos);
    canonicalize_quat(mw.last_resolved_target_rot);
    canonicalize_f3(mw.last_warped_delta_pos);
    canonicalize_quat(mw.last_warped_delta_rot);
    canonicalize_f3(mw.accumulated_warp_offset);
    canonicalize_f3(mw.last_hand_ik_world_pos);
    std::sort(mw.targets.begin(), mw.targets.end(),
              [](const SaveMotionWarpTarget& a, const SaveMotionWarpTarget& b) noexcept {
                  return a.name < b.name;
              });
    for (auto& t : mw.targets) {
        canonicalize_f3(t.position);
        canonicalize_quat(t.rotation);
        canonicalize_f3(t.local_offset);
        canonicalize_quat(t.local_rot_offset);
        t.approach_distance = canonical_f32(t.approach_distance);
        canonicalize_f3(t.facing_pos);
        canonicalize_f3(t.hand_ik_world_pos);
    }
}

void canonicalize_adv_anim(SaveAdvancedAnimState& adv) noexcept {
    if (adv.motion_matcher) canonicalize_motion_matcher(*adv.motion_matcher);
    if (adv.inertializer) canonicalize_inertializer(*adv.inertializer);
    if (adv.foot_placement) canonicalize_foot_placement(*adv.foot_placement);
    for (auto& a : adv.aim_iks) canonicalize_aim_ik(a);
    for (auto& h : adv.hand_iks) canonicalize_hand_ik(h);
    if (adv.graph_motion_matcher) canonicalize_motion_matcher(*adv.graph_motion_matcher);
    if (adv.graph_inertializer) canonicalize_inertializer(*adv.graph_inertializer);
    if (adv.graph_foot_placement) canonicalize_foot_placement(*adv.graph_foot_placement);
    for (auto& a : adv.graph_aim_iks) canonicalize_aim_ik(a);
    for (auto& h : adv.graph_hand_iks) canonicalize_hand_ik(h);
    if (adv.control_rig) canonicalize_control_rig(*adv.control_rig);
    if (adv.motion_warper) canonicalize_motion_warper(*adv.motion_warper);
}

void canonicalize_anim_sm(SaveAnimSmState& sm) {
    sm.current_time = canonical_f32(sm.current_time);
    sm.next_time = canonical_f32(sm.next_time);
    sm.transition_duration = canonical_f32(sm.transition_duration);
    sm.transition_elapsed = canonical_f32(sm.transition_elapsed);
    std::sort(sm.params.begin(), sm.params.end(),
              [](const SaveAnimSmParam& a, const SaveAnimSmParam& b) noexcept {
                  return a.name < b.name;
              });
    for (SaveAnimSmParam& p : sm.params) {
        p.float_val = canonical_f32(p.float_val);
    }
}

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
        sq.post_exposure = canonical_f32(sq.post_exposure);
        sq.post_dof_focus_dist = canonical_f32(sq.post_dof_focus_dist);
        sq.post_dof_aperture = canonical_f32(sq.post_dof_aperture);
        sq.post_dof_focal_length = canonical_f32(sq.post_dof_focal_length);
        sq.post_bloom_intensity = canonical_f32(sq.post_bloom_intensity);
        sq.post_letterbox_aspect = canonical_f32(sq.post_letterbox_aspect);
        sq.post_fade_rgba = Float4{
            canonical_f32(sq.post_fade_rgba.x), canonical_f32(sq.post_fade_rgba.y),
            canonical_f32(sq.post_fade_rgba.z), canonical_f32(sq.post_fade_rgba.w)};
        for (auto& s : sq.active_subtitles) {
            s.start_sec = canonical_f32(s.start_sec);
            s.end_sec = canonical_f32(s.end_sec);
            s.color = Float4{canonical_f32(s.color.x), canonical_f32(s.color.y),
                             canonical_f32(s.color.z), canonical_f32(s.color.w)};
        }
        for (auto& p : sq.active_material_params) {
            p.value = Float4{canonical_f32(p.value.x), canonical_f32(p.value.y),
                             canonical_f32(p.value.z), canonical_f32(p.value.w)};
        }
        for (auto& a : sq.active_anim_blends) {
            a.clip_time_sec = canonical_f32(a.clip_time_sec);
            a.layer_weight = canonical_f32(a.layer_weight);
            a.param_value = canonical_f32(a.param_value);
            a.morph_weight = canonical_f32(a.morph_weight);
        }
    }

    std::sort(data.entities.begin(), data.entities.end(),
              [](const SaveEntitySnapshot& a, const SaveEntitySnapshot& b) noexcept {
                  return a.id < b.id;
              });
    for (SaveEntitySnapshot& ent : data.entities) {
        if (ent.character_controller) {
            auto& cc = *ent.character_controller;
            cc.controller_vy = canonical_f32(cc.controller_vy);
            cc.yaw = canonical_f32(cc.yaw);
            cc.last_ground_pos = Float3{
                canonical_f32(cc.last_ground_pos.x),
                canonical_f32(cc.last_ground_pos.y),
                canonical_f32(cc.last_ground_pos.z)
            };
            cc.last_ground_rot = Quat{
                canonical_f32(cc.last_ground_rot.x),
                canonical_f32(cc.last_ground_rot.y),
                canonical_f32(cc.last_ground_rot.z),
                canonical_f32(cc.last_ground_rot.w)
            };
            std::sort(cc.prev_triggers.begin(), cc.prev_triggers.end(),
                      [](const SaveCcTriggerOverlap& a, const SaveCcTriggerOverlap& b) noexcept {
                          return a.entity_id < b.entity_id;
                      });
            for (auto& tr : cc.prev_triggers) {
                tr.normal = Float3{canonical_f32(tr.normal.x), canonical_f32(tr.normal.y), canonical_f32(tr.normal.z)};
                tr.point = Float3{canonical_f32(tr.point.x), canonical_f32(tr.point.y), canonical_f32(tr.point.z)};
            }
        }
        if (ent.skinned_mesh) {
            auto& sk = *ent.skinned_mesh;
            std::sort(sk.layers.begin(), sk.layers.end(),
                      [](const SaveAnimLayerState& a, const SaveAnimLayerState& b) noexcept {
                          return a.layer_index < b.layer_index;
                      });
            for (auto& lyr : sk.layers) {
                if (lyr.state_machine) {
                    canonicalize_anim_sm(*lyr.state_machine);
                }
            }
            if (sk.state_machine) {
                canonicalize_anim_sm(*sk.state_machine);
            }
            if (sk.anim_graph) {
                auto& ag = *sk.anim_graph;
                ag.current_time_sec = canonical_f64(ag.current_time_sec);
                ag.current_phase = canonical_f64(ag.current_phase);
                ag.next_time_sec = canonical_f64(ag.next_time_sec);
                ag.next_phase = canonical_f64(ag.next_phase);
                ag.transition_elapsed = canonical_f64(ag.transition_elapsed);
                ag.transition_duration = canonical_f64(ag.transition_duration);
                for (auto& l : ag.layers) {
                    l.time_sec = canonical_f64(l.time_sec);
                    l.phase = canonical_f64(l.phase);
                    l.weight = canonical_f32(l.weight);
                }
                for (auto& p : ag.params) {
                    p.float_val = canonical_f32(p.float_val);
                }
                for (auto& ik : ag.two_bone_iks) {
                    ik.target_pos = Float3{canonical_f32(ik.target_pos.x), canonical_f32(ik.target_pos.y), canonical_f32(ik.target_pos.z)};
                    ik.pole_target = Float3{canonical_f32(ik.pole_target.x), canonical_f32(ik.pole_target.y), canonical_f32(ik.pole_target.z)};
                    ik.weight = canonical_f32(ik.weight);
                }
                for (auto& ik : ag.fabrik_iks) {
                    ik.target_pos = Float3{canonical_f32(ik.target_pos.x), canonical_f32(ik.target_pos.y), canonical_f32(ik.target_pos.z)};
                    ik.weight = canonical_f32(ik.weight);
                }
            }
            for (float& mw : sk.morph_weights) mw = canonical_f32(mw);
            std::sort(sk.morph_overrides.begin(), sk.morph_overrides.end(),
                      [](const SaveMorphOverride& a, const SaveMorphOverride& b) noexcept {
                          return a.target_index < b.target_index;
                      });
            for (auto& mo : sk.morph_overrides) mo.weight = canonical_f32(mo.weight);
            sk.last_root_motion_pos = Float3{canonical_f32(sk.last_root_motion_pos.x), canonical_f32(sk.last_root_motion_pos.y), canonical_f32(sk.last_root_motion_pos.z)};
            sk.last_root_motion_rot = Quat{canonical_f32(sk.last_root_motion_rot.x), canonical_f32(sk.last_root_motion_rot.y), canonical_f32(sk.last_root_motion_rot.z), canonical_f32(sk.last_root_motion_rot.w)};
            sk.pending_root_motion_pos = Float3{canonical_f32(sk.pending_root_motion_pos.x), canonical_f32(sk.pending_root_motion_pos.y), canonical_f32(sk.pending_root_motion_pos.z)};
            sk.pending_root_motion_rot = Quat{canonical_f32(sk.pending_root_motion_rot.x), canonical_f32(sk.pending_root_motion_rot.y), canonical_f32(sk.pending_root_motion_rot.z), canonical_f32(sk.pending_root_motion_rot.w)};
            if (sk.advanced_anim) {
                canonicalize_adv_anim(*sk.advanced_anim);
            }
        }
        if (ent.audio_source) {
            ent.audio_source->playhead_frame = canonical_f64(ent.audio_source->playhead_frame);
        }
        if (ent.script) {
            std::sort(ent.script->vm_vars.begin(), ent.script->vm_vars.end(),
                      [](const SaveScriptVmVar& a, const SaveScriptVmVar& b) noexcept {
                          if (a.name_hash != b.name_hash) return a.name_hash < b.name_hash;
                          return a.reg_idx < b.reg_idx;
                      });
            ent.script->last_event_float = canonical_f32(ent.script->last_event_float);
        }
        if (ent.ai_agent) {
            ent.ai_agent->facing = Float3{
                canonical_f32(ent.ai_agent->facing.x),
                canonical_f32(ent.ai_agent->facing.y),
                canonical_f32(ent.ai_agent->facing.z)
            };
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

    std::sort(data.physics_active_pairs.begin(), data.physics_active_pairs.end(),
              [](const SavePhysicsActivePair& a, const SavePhysicsActivePair& b) noexcept {
                  if (a.entity_a != b.entity_a) return a.entity_a < b.entity_a;
                  if (a.entity_b != b.entity_b) return a.entity_b < b.entity_b;
                  return a.is_trigger < b.is_trigger;
              });
    for (auto& ap : data.physics_active_pairs) {
        ap.normal = Float3{canonical_f32(ap.normal.x), canonical_f32(ap.normal.y), canonical_f32(ap.normal.z)};
        ap.point = Float3{canonical_f32(ap.point.x), canonical_f32(ap.point.y), canonical_f32(ap.point.z)};
        ap.impulse = canonical_f32(ap.impulse);
    }

    if (data.particles) {
        auto& ps = *data.particles;
        std::sort(ps.emitters.begin(), ps.emitters.end(),
                  [](const SaveParticleEmitterRuntime& a, const SaveParticleEmitterRuntime& b) noexcept {
                      if (a.entity_id != b.entity_id) return a.entity_id < b.entity_id;
                      return a.entity_name < b.entity_name;
                  });
        for (auto& em : ps.emitters) {
            em.spawn_accum = canonical_f32(em.spawn_accum);
            em.burst_timer = canonical_f32(em.burst_timer);
        }
        std::sort(ps.vfx_graphs.begin(), ps.vfx_graphs.end(),
                  [](const SaveVfxGraphBinding& a, const SaveVfxGraphBinding& b) noexcept {
                      if (a.entity_id != b.entity_id) return a.entity_id < b.entity_id;
                      if (a.entity_name != b.entity_name) return a.entity_name < b.entity_name;
                      return a.source_uri < b.source_uri;
                  });
        for (auto& vg : ps.vfx_graphs) {
            vg.elapsed_sec = canonical_f32(vg.elapsed_sec);
            for (auto& st : vg.stages) {
                st.live_override.spawn_rate_scale = canonical_f32(st.live_override.spawn_rate_scale);
                st.live_override.curl_strength = canonical_f32(st.live_override.curl_strength);
                st.live_override.soft_fade_dist = canonical_f32(st.live_override.soft_fade_dist);
                st.elapsed_sec = canonical_f32(st.elapsed_sec);
                st.spawn_accum = canonical_f32(st.spawn_accum);
                st.uv_scroll_offset = canonical_f32(st.uv_scroll_offset);
                for (auto& ms : st.mesh_states) {
                    ms.scale = canonical_f32(ms.scale);
                }
                for (auto& pb : st.pending_bursts) {
                    pb.speed_scale = canonical_f32(pb.speed_scale);
                }
            }
        }
    }

    if (data.crowd) {
        std::sort(data.crowd->agents.begin(), data.crowd->agents.end(),
                  [](const SaveCrowdAgent& a, const SaveCrowdAgent& b) noexcept {
                      if (a.handle != b.handle) return a.handle < b.handle;
                      if (a.entity_id != b.entity_id) return a.entity_id < b.entity_id;
                      return a.entity_name < b.entity_name;
                  });
    }

    if (data.input_buffer) {
        auto& ib = *data.input_buffer;
        ib.buffer_window_sec = canonical_f32(ib.buffer_window_sec);
        ib.mouse_pos = Float2{canonical_f32(ib.mouse_pos.x), canonical_f32(ib.mouse_pos.y)};
        for (float& v : ib.buffered_press_ttl) v = canonical_f32(v);
        for (float& v : ib.axes) v = canonical_f32(v);
        auto sort_dedup = [](std::vector<uint16_t>& v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        };
        sort_dedup(ib.held_keys);
        sort_dedup(ib.pending_key_pressed);
        sort_dedup(ib.pending_key_released);
        sort_dedup(ib.step_key_pressed);
        sort_dedup(ib.step_key_released);
    }

    std::sort(data.plugin_states.begin(), data.plugin_states.end(),
              [](const SavePluginState& a, const SavePluginState& b) noexcept {
                  return a.plugin_name < b.plugin_name;
              });
    if (data.destruction_env.has_value()) {
        auto& de = *data.destruction_env;
        de.debris_lifetime_sec = canonical_f32(de.debris_lifetime_sec);
        de.water_surface_y = canonical_f32(de.water_surface_y);
        std::sort(de.destructibles.begin(), de.destructibles.end(),
                  [](const SaveDestructibleState& a, const SaveDestructibleState& b) noexcept {
                      if (a.source_entity_id.hi != b.source_entity_id.hi) {
                          return a.source_entity_id.hi < b.source_entity_id.hi;
                      }
                      return a.source_entity_id.lo < b.source_entity_id.lo;
                  });
        for (auto& d : de.destructibles) {
            d.health = canonical_f32(d.health);
            d.max_health = canonical_f32(d.max_health);
            d.fracture_threshold = canonical_f32(d.fracture_threshold);
            d.blast_impulse_scale = canonical_f32(d.blast_impulse_scale);
            d.total_mass = canonical_f32(d.total_mass);
            d.breach_fraction = canonical_f32(d.breach_fraction);
            d.debris_metallic = canonical_f32(d.debris_metallic);
            d.debris_roughness = canonical_f32(d.debris_roughness);
            for (float& ch : d.chunk_health) ch = canonical_f32(ch);
        }
        for (auto& dp : de.debris_pool) {
            dp.age_sec = canonical_f32(dp.age_sec);
            dp.lifetime_sec = canonical_f32(dp.lifetime_sec);
        }
        for (auto& fb : de.foliage_bends) {
            fb.radius = canonical_f32(fb.radius);
            fb.strength = canonical_f32(fb.strength);
            fb.decay_rate = canonical_f32(fb.decay_rate);
            fb.age_sec = canonical_f32(fb.age_sec);
        }
        for (auto& sr : de.surface_ripples) {
            sr.radius = canonical_f32(sr.radius);
            sr.max_radius = canonical_f32(sr.max_radius);
            sr.speed = canonical_f32(sr.speed);
            sr.wavelength = canonical_f32(sr.wavelength);
            sr.amplitude = canonical_f32(sr.amplitude);
            sr.decay = canonical_f32(sr.decay);
            sr.age_sec = canonical_f32(sr.age_sec);
        }
    }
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

    // 7. Optional Rank 2 lossless determinism extensions (backward-compatible tagged trailing block)
    if (has_determinism_extensions(data)) {
        const bool emit_v2_seq = has_v2_sequence_extensions(data);
        const bool emit_world_origin = has_world_origin_extension(data);
        const bool emit_destruction_env = has_destruction_env_extension(data);
        const bool emit_vfx_graphs = has_vfx_graphs_extension(data);
        const uint32_t det2_ver = (emit_world_origin || emit_destruction_env || emit_vfx_graphs)
            ? 3u
            : (emit_v2_seq ? 2u : 1u);
        write_u32_le(out, kDeterminismExtSectionTag);
        write_u32_le(out, det2_ver); // 1=legacy, 2=+Rank 12 v2 seq, 3=+feature-bitmask (+Rank 16 WorldOrigin +Rank 17 DestructionEnv)
        write_u64_le(out, data.meta.prefab_spawn_seq);
        write_u64_le(out, data.meta.physics_rng_state);
        write_u64_le(out, data.meta.ai_rng_state);
        write_u64_le(out, data.meta.script_rng_state);

        // 7a. Per-entity extensions (keyed by index into sorted data.entities)
        uint32_t ext_ent_count = 0u;
        for (const SaveEntitySnapshot& ent : data.entities) {
            if (entity_det2_mask(ent) != 0u) ++ext_ent_count;
        }
        write_u32_le(out, ext_ent_count);
        for (uint32_t ei = 0u; ei < static_cast<uint32_t>(data.entities.size()); ++ei) {
            const SaveEntitySnapshot& ent = data.entities[ei];
            const uint8_t mask = entity_det2_mask(ent);
            if (mask == 0u) continue;
            write_u32_le(out, ei);
            write_u8(out, mask);

            if ((mask & kDet2EntBitCc) != 0u) {
                const auto& cc = *ent.character_controller;
                write_f32_le(out, cc.controller_vy);
                write_f32_le(out, cc.yaw);
                write_entity_id_le(out, cc.ground_entity_id);
                write_f3_le(out, cc.last_ground_pos);
                write_quat_le(out, cc.last_ground_rot);
                write_u8(out, cc.has_last_ground_pose ? 1u : 0u);
                write_u32_le(out, static_cast<uint32_t>(cc.prev_triggers.size()));
                for (const SaveCcTriggerOverlap& tr : cc.prev_triggers) {
                    write_entity_id_le(out, tr.entity_id);
                    write_f3_le(out, tr.normal);
                    write_f3_le(out, tr.point);
                }
            }
            if ((mask & kDet2EntBitSkin) != 0u) {
                const auto& sk = *ent.skinned_mesh;
                write_u8(out, sk.anim_graph.has_value() ? 1u : 0u);
                if (sk.anim_graph) {
                    const auto& ag = *sk.anim_graph;
                    write_u32_le(out, ag.current_state);
                    write_u32_le(out, ag.next_state);
                    write_u8(out, ag.in_transition ? 1u : 0u);
                    write_f64_le(out, ag.current_time_sec);
                    write_f64_le(out, ag.current_phase);
                    write_f64_le(out, ag.next_time_sec);
                    write_f64_le(out, ag.next_phase);
                    write_f64_le(out, ag.transition_elapsed);
                    write_f64_le(out, ag.transition_duration);
                    write_u32_le(out, static_cast<uint32_t>(ag.layers.size()));
                    for (const auto& l : ag.layers) {
                        write_f64_le(out, l.time_sec);
                        write_f64_le(out, l.phase);
                        write_f32_le(out, l.weight);
                    }
                    write_u32_le(out, static_cast<uint32_t>(ag.params.size()));
                    for (const auto& p : ag.params) {
                        write_f32_le(out, p.float_val);
                        write_i32_le(out, p.int_val);
                        write_u8(out, p.bool_val ? 1u : 0u);
                        write_u8(out, p.trigger_pending ? 1u : 0u);
                    }
                    write_u32_le(out, static_cast<uint32_t>(ag.two_bone_iks.size()));
                    for (const auto& ik : ag.two_bone_iks) {
                        write_f3_le(out, ik.target_pos);
                        write_f3_le(out, ik.pole_target);
                        write_u8(out, ik.has_pole_target ? 1u : 0u);
                        write_f32_le(out, ik.weight);
                    }
                    write_u32_le(out, static_cast<uint32_t>(ag.fabrik_iks.size()));
                    for (const auto& ik : ag.fabrik_iks) {
                        write_f3_le(out, ik.target_pos);
                        write_f32_le(out, ik.weight);
                    }
                }
                write_u8(out, sk.state_machine.has_value() ? 1u : 0u);
                if (sk.state_machine) {
                    write_anim_sm_le(out, *sk.state_machine);
                }
                write_u8(out, sk.use_state_machine ? 1u : 0u);
                uint32_t lyr_sm_count = 0u;
                for (const auto& lyr : sk.layers) {
                    if (lyr.state_machine.has_value()) ++lyr_sm_count;
                }
                write_u32_le(out, lyr_sm_count);
                for (uint32_t li = 0u; li < static_cast<uint32_t>(sk.layers.size()); ++li) {
                    if (!sk.layers[li].state_machine) continue;
                    write_u32_le(out, li);
                    write_anim_sm_le(out, *sk.layers[li].state_machine);
                }
                write_u32_le(out, static_cast<uint32_t>(sk.morph_weights.size()));
                for (float mw : sk.morph_weights) write_f32_le(out, mw);
                write_u32_le(out, static_cast<uint32_t>(sk.morph_overrides.size()));
                for (const auto& mo : sk.morph_overrides) {
                    write_u32_le(out, mo.target_index);
                    write_f32_le(out, mo.weight);
                }
                write_u8(out, sk.has_root_motion_state ? 1u : 0u);
                if (sk.has_root_motion_state) {
                    write_f3_le(out, sk.last_root_motion_pos);
                    write_quat_le(out, sk.last_root_motion_rot);
                    write_f3_le(out, sk.pending_root_motion_pos);
                    write_quat_le(out, sk.pending_root_motion_rot);
                }
                write_u32_le(out, static_cast<uint32_t>(sk.two_bone_iks.size()));
                for (const auto& ik : sk.two_bone_iks) {
                    write_u32_le(out, ik.root_joint);
                    write_u32_le(out, ik.mid_joint);
                    write_u32_le(out, ik.end_joint);
                    write_f3_le(out, ik.target_pos);
                    write_f3_le(out, ik.pole_target);
                    write_u8(out, ik.use_pole_target ? 1u : 0u);
                    write_f32_le(out, ik.weight);
                    write_f32_le(out, ik.max_extension_ratio);
                }
                write_u32_le(out, static_cast<uint32_t>(sk.fabrik_iks.size()));
                for (const auto& ik : sk.fabrik_iks) {
                    write_u32_le(out, static_cast<uint32_t>(ik.chain_joints.size()));
                    for (uint32_t cj : ik.chain_joints) write_u32_le(out, cj);
                    write_f3_le(out, ik.target_pos);
                    write_f32_le(out, ik.tolerance);
                    write_u32_le(out, ik.max_iterations);
                    write_f32_le(out, ik.weight);
                    write_u32_le(out, static_cast<uint32_t>(ik.max_cone_angles_deg.size()));
                    for (float ca : ik.max_cone_angles_deg) write_f32_le(out, ca);
                    write_f32_le(out, ik.default_max_cone_angle_deg);
                }
            }
            if ((mask & kDet2EntBitAudio) != 0u) {
                const auto& au = *ent.audio_source;
                write_f64_le(out, au.playhead_frame);
                write_u8(out, au.logical_active ? 1u : 0u);
            }
            if ((mask & kDet2EntBitScript) != 0u) {
                const auto& sc = *ent.script;
                write_u32_le(out, static_cast<uint32_t>(sc.vm_entity_regs.size()));
                for (const EntityId& eid : sc.vm_entity_regs) write_entity_id_le(out, eid);
                write_u32_le(out, static_cast<uint32_t>(sc.vm_string_regs.size()));
                for (uint32_t sr : sc.vm_string_regs) write_u32_le(out, sr);
                write_u32_le(out, static_cast<uint32_t>(sc.vm_dynamic_strings.size()));
                for (const std::string& ds : sc.vm_dynamic_strings) write_string_le(out, ds);
                write_entity_id_le(out, sc.last_event_entity);
                write_f32_le(out, sc.last_event_float);
                write_u32_le(out, sc.last_event_str_idx);
                write_u32_le(out, sc.paused_pc);
                write_u32_le(out, sc.paused_node_id);
                write_u8(out, sc.is_paused ? 1u : 0u);
            }
            if ((mask & kDet2EntBitAi) != 0u) {
                write_f3_le(out, ent.ai_agent->facing);
            }
            if ((mask & kDet2EntBitAdvAnim) != 0u) {
                write_adv_anim_le(out, *ent.skinned_mesh->advanced_anim);
            }
        }

        // 7b. Physics active contact/trigger pair history
        write_u32_le(out, static_cast<uint32_t>(data.physics_active_pairs.size()));
        for (const SavePhysicsActivePair& ap : data.physics_active_pairs) {
            write_entity_id_le(out, ap.entity_a);
            write_entity_id_le(out, ap.entity_b);
            write_f3_le(out, ap.normal);
            write_f3_le(out, ap.point);
            write_f32_le(out, ap.impulse);
            write_u8(out, ap.is_trigger ? 1u : 0u);
        }

        // 7c. Physics joints & warm-start lambdas
        write_u32_le(out, static_cast<uint32_t>(data.physics_joints.size()));
        for (const SavePhysicsJoint& j : data.physics_joints) {
            write_u8(out, j.type);
            write_entity_id_le(out, j.entity_a);
            write_entity_id_le(out, j.entity_b);
            write_f3_le(out, j.local_anchor_a);
            write_f3_le(out, j.local_anchor_b);
            write_f3_le(out, j.local_axis_a);
            write_f3_le(out, j.local_axis_b);
            write_quat_le(out, j.reference_rotation);
            write_u8(out, j.use_current_relative_rotation ? 1u : 0u);
            write_f32_le(out, j.desc_rest_length);
            write_f32_le(out, j.min_distance);
            write_f32_le(out, j.max_distance);
            write_u8(out, j.enable_limits ? 1u : 0u);
            write_f32_le(out, j.lower_limit);
            write_f32_le(out, j.upper_limit);
            write_u8(out, j.enable_motor ? 1u : 0u);
            write_f32_le(out, j.motor_target_velocity);
            write_f32_le(out, j.max_motor_force);
            write_f32_le(out, j.compliance);
            write_f32_le(out, j.damping);
            write_f32_le(out, j.break_force);
            write_u8(out, j.collide_connected ? 1u : 0u);
            write_quat_le(out, j.q_ref);
            write_f32_le(out, j.rest_length);
            write_u8(out, j.broken ? 1u : 0u);
            for (float v : j.lambda_lin) write_f32_le(out, v);
            for (float v : j.lambda_ang) write_f32_le(out, v);
            write_f32_le(out, j.lambda_limit);
            write_f32_le(out, j.lambda_motor);
        }

        // 7d. ParticleSystemCpu full snapshot
        write_u8(out, data.particles.has_value() ? 1u : 0u);
        if (data.particles) {
            const auto& ps = *data.particles;
            write_u64_le(out, ps.session_rng_seed);
            write_u32_le(out, static_cast<uint32_t>(ps.emitters.size()));
            for (const auto& em : ps.emitters) {
                write_entity_id_le(out, em.entity_id);
                write_string_le(out, em.entity_name);
                write_u32_le(out, em.parent_cap);
                write_u32_le(out, em.sub_slots);
                write_u32_le(out, em.ring_cursor);
                write_u32_le(out, em.tick_index);
                write_f32_le(out, em.spawn_accum);
                write_f32_le(out, em.burst_timer);
                write_u8(out, em.initial_burst_done ? 1u : 0u);
                write_u64_le(out, em.total_spawned);
                write_u64_le(out, em.sub_emits);
                write_u32_le(out, em.alive_count);
                write_u32_le(out, static_cast<uint32_t>(em.particles.size()));
                for (const auto& p : em.particles) {
                    write_f4_le(out, p.pos_age);
                    write_f4_le(out, p.vel_lifetime);
                    write_f4_le(out, p.color);
                    write_f4_le(out, p.size_rot_ang_flags);
                }
                write_u32_le(out, static_cast<uint32_t>(em.pending_bursts.size()));
                for (const auto& b : em.pending_bursts) write_particle_burst_le(out, b);
                write_u32_le(out, static_cast<uint32_t>(em.ribbon_points.size()));
                for (const auto& rp : em.ribbon_points) {
                    write_f3_le(out, rp.position);
                    write_f32_le(out, rp.age);
                    write_f32_le(out, rp.max_age);
                }
            }
            write_u32_le(out, static_cast<uint32_t>(ps.pre_sync_entity_bursts.size()));
            for (const auto& eb : ps.pre_sync_entity_bursts) {
                write_entity_id_le(out, eb.entity_id);
                write_particle_burst_le(out, eb.burst);
            }
            write_u32_le(out, static_cast<uint32_t>(ps.pre_sync_name_bursts.size()));
            for (const auto& nb : ps.pre_sync_name_bursts) {
                write_string_le(out, nb.entity_name);
                write_particle_burst_le(out, nb.burst);
            }
        }

        // 7e. CrowdManager snapshot
        write_u8(out, data.crowd.has_value() ? 1u : 0u);
        if (data.crowd) {
            const auto& cr = *data.crowd;
            write_u32_le(out, cr.max_agents);
            write_u32_le(out, static_cast<uint32_t>(cr.agents.size()));
            for (const auto& ag : cr.agents) {
                write_u32_le(out, ag.handle);
                write_entity_id_le(out, ag.entity_id);
                write_string_le(out, ag.entity_name);
                write_f32_le(out, ag.radius);
                write_f32_le(out, ag.height);
                write_f32_le(out, ag.max_speed);
                write_f32_le(out, ag.max_acceleration);
                write_f32_le(out, ag.avoidance_horizon);
                write_f32_le(out, ag.separation_weight);
                write_f32_le(out, ag.arrival_tolerance);
                write_u8(out, ag.auto_replan ? 1u : 0u);
                write_u32_le(out, ag.include_flags);
                write_u32_le(out, ag.exclude_flags);
                write_f3_le(out, ag.search_extents);
                write_u8(out, ag.allow_off_mesh_links ? 1u : 0u);
                write_u8(out, ag.allow_partial_path ? 1u : 0u);
                write_u32_le(out, ag.max_nodes_expanded);
                write_u8(out, ag.state);
                write_f3_le(out, ag.position);
                write_f3_le(out, ag.velocity);
                write_f3_le(out, ag.desired_velocity);
                write_f3_le(out, ag.target);
                write_u8(out, ag.has_target ? 1u : 0u);
                write_u64_le(out, ag.current_poly);
                write_u32_le(out, static_cast<uint32_t>(ag.waypoints.size()));
                for (const auto& wp : ag.waypoints) {
                    write_f3_le(out, wp.position);
                    write_u64_le(out, wp.poly_ref);
                    write_u8(out, wp.off_mesh_flags);
                }
                write_u32_le(out, static_cast<uint32_t>(ag.poly_corridor.size()));
                for (uint64_t pr : ag.poly_corridor) write_u64_le(out, pr);
                write_f32_le(out, ag.path_total_length);
                write_u8(out, ag.path_partial ? 1u : 0u);
                write_u8(out, ag.path_valid ? 1u : 0u);
                write_u32_le(out, ag.waypoint_index);
                write_u64_le(out, ag.last_nav_version);
                write_u32_le(out, ag.replan_count);
            }
        }

        // 7f. FixedStepInputBuffer snapshot
        write_u8(out, data.input_buffer.has_value() ? 1u : 0u);
        if (data.input_buffer) {
            const auto& ib = *data.input_buffer;
            write_f32_le(out, ib.buffer_window_sec);
            write_u32_le(out, ib.held_actions);
            write_u32_le(out, ib.pending_pressed);
            write_u32_le(out, ib.pending_released);
            write_u32_le(out, ib.step_just_pressed);
            write_u32_le(out, ib.step_just_released);
            write_u32_le(out, ib.buffered_press_active);
            write_u32_le(out, static_cast<uint32_t>(ib.buffered_press_ttl.size()));
            for (float ttl : ib.buffered_press_ttl) write_f32_le(out, ttl);
            write_u32_le(out, static_cast<uint32_t>(ib.axes.size()));
            for (float ax : ib.axes) write_f32_le(out, ax);
            write_f2_le(out, ib.mouse_pos);
            write_u8(out, ib.held_mouse);
            write_u8(out, ib.pending_mouse_pressed);
            write_u8(out, ib.pending_mouse_released);
            write_u8(out, ib.step_mouse_pressed);
            write_u8(out, ib.step_mouse_released);
            auto write_u16_vec = [&](const std::vector<uint16_t>& v) {
                write_u32_le(out, static_cast<uint32_t>(v.size()));
                for (uint16_t x : v) write_u16_le(out, x);
            };
            write_u16_vec(ib.held_keys);
            write_u16_vec(ib.pending_key_pressed);
            write_u16_vec(ib.pending_key_released);
            write_u16_vec(ib.step_key_pressed);
            write_u16_vec(ib.step_key_released);
            write_u8(out, ib.key_mods);
            write_string_le(out, ib.pending_text_input);
            write_string_le(out, ib.step_text_input);
        }

        // 7g. AI pending sounds
        write_u32_le(out, static_cast<uint32_t>(data.ai_pending_sounds.size()));
        for (const auto& s : data.ai_pending_sounds) {
            write_f3_le(out, s.position);
            write_f32_le(out, s.loudness);
            write_entity_id_le(out, s.source_id);
            write_string_le(out, s.tag);
            write_u32_le(out, s.team_id);
        }

        // 7h. Script pending custom events
        write_u32_le(out, static_cast<uint32_t>(data.script_pending_events.size()));
        for (const auto& ev : data.script_pending_events) {
            write_string_le(out, ev.event_name);
            write_entity_id_le(out, ev.source_id);
            write_f32_le(out, ev.float_arg);
            write_string_le(out, ev.string_arg);
        }

        // 7i. Plugin states
        write_u32_le(out, static_cast<uint32_t>(data.plugin_states.size()));
        for (const auto& ps : data.plugin_states) {
            write_string_le(out, ps.plugin_name);
            write_u32_le(out, static_cast<uint32_t>(ps.data.size()));
            if (!ps.data.empty()) {
                out.insert(out.end(), ps.data.begin(), ps.data.end());
            }
        }

        // 7j. Rank 12 v2 cinematic sequence state, Rank 16 LWC WorldOriginState, Rank 17 DestructionEnv, & Rank 18 VfxGraphs
        if (det2_ver >= 3u) {
            uint32_t feat_bits = 0u;
            if (emit_v2_seq) feat_bits |= kDet2FeatBitV2Sequence;
            if (emit_world_origin) feat_bits |= kDet2FeatBitWorldOrigin;
            if (emit_destruction_env) feat_bits |= kDet2FeatBitDestructionEnv;
            if (emit_vfx_graphs) feat_bits |= kDet2FeatBitVfxGraphs;
            write_u32_le(out, feat_bits);
        }
        if (emit_v2_seq && data.meta.active_sequence) {
            const SaveSequenceState& sq = *data.meta.active_sequence;
            write_u32_le(out, sq.schema_version);
            write_u8(out, sq.has_cinematic_post ? 1u : 0u);
            write_f32_le(out, sq.post_exposure);
            write_f32_le(out, sq.post_dof_focus_dist);
            write_f32_le(out, sq.post_dof_aperture);
            write_f32_le(out, sq.post_dof_focal_length);
            write_f32_le(out, sq.post_bloom_intensity);
            write_f32_le(out, sq.post_letterbox_aspect);
            write_f32_le(out, sq.post_fade_rgba.x);
            write_f32_le(out, sq.post_fade_rgba.y);
            write_f32_le(out, sq.post_fade_rgba.z);
            write_f32_le(out, sq.post_fade_rgba.w);

            write_u32_le(out, static_cast<uint32_t>(sq.active_subtitles.size()));
            for (const auto& sub : sq.active_subtitles) {
                write_f32_le(out, sub.start_sec);
                write_f32_le(out, sub.end_sec);
                write_string_le(out, sub.speaker);
                write_string_le(out, sub.text);
                write_f32_le(out, sub.color.x);
                write_f32_le(out, sub.color.y);
                write_f32_le(out, sub.color.z);
                write_f32_le(out, sub.color.w);
            }

            write_u32_le(out, static_cast<uint32_t>(sq.active_material_params.size()));
            for (const auto& mp : sq.active_material_params) {
                write_string_le(out, mp.target_entity);
                write_string_le(out, mp.param_name);
                write_u8(out, mp.value_kind);
                write_f32_le(out, mp.value.x);
                write_f32_le(out, mp.value.y);
                write_f32_le(out, mp.value.z);
                write_f32_le(out, mp.value.w);
            }

            write_u32_le(out, static_cast<uint32_t>(sq.active_anim_blends.size()));
            for (const auto& ab : sq.active_anim_blends) {
                write_string_le(out, ab.target_entity);
                write_u32_le(out, ab.clip_index);
                write_u8(out, ab.has_clip ? 1u : 0u);
                write_f32_le(out, ab.clip_time_sec);
                write_u32_le(out, ab.layer_index);
                write_f32_le(out, ab.layer_weight);
                write_string_le(out, ab.param_name);
                write_f32_le(out, ab.param_value);
                write_u8(out, ab.has_param ? 1u : 0u);
                write_u32_le(out, ab.morph_index);
                write_f32_le(out, ab.morph_weight);
                write_u8(out, ab.has_morph ? 1u : 0u);
            }
        }
        if (emit_world_origin && data.meta.world_origin) {
            const SaveWorldOriginState& wo = *data.meta.world_origin;
            write_f64_le(out, canonical_f64(wo.origin_x));
            write_f64_le(out, canonical_f64(wo.origin_y));
            write_f64_le(out, canonical_f64(wo.origin_z));
            write_i64_le(out, wo.sector_x);
            write_i64_le(out, wo.sector_y);
            write_i64_le(out, wo.sector_z);
            write_f64_le(out, canonical_f64(wo.sector_size_m));
            write_f64_le(out, canonical_f64(wo.rebase_threshold_m));
            write_u64_le(out, wo.rebase_count);
            write_f64_le(out, canonical_f64(wo.rebase_delta_x));
            write_f64_le(out, canonical_f64(wo.rebase_delta_y));
            write_f64_le(out, canonical_f64(wo.rebase_delta_z));
            write_u8(out, wo.rebase_y ? 1u : 0u);
            write_u8(out, wo.auto_rebase_enabled ? 1u : 0u);
        }
        if (emit_destruction_env && data.destruction_env) {
            const SaveDestructionEnvState& de = *data.destruction_env;
            write_u32_le(out, de.max_active_debris);
            write_f32_le(out, de.debris_lifetime_sec);
            write_u64_le(out, de.next_event_id);
            write_u64_le(out, de.next_debris_id);

            write_u32_le(out, static_cast<uint32_t>(de.destructibles.size()));
            for (const auto& d : de.destructibles) {
                write_entity_id_le(out, d.source_entity_id);
                write_f3_le(out, d.anchor_pos);
                write_quat_le(out, d.anchor_rot);
                write_f32_le(out, d.health);
                write_f32_le(out, d.max_health);
                write_f32_le(out, d.fracture_threshold);
                write_f32_le(out, d.blast_impulse_scale);
                write_f32_le(out, d.total_mass);
                write_f32_le(out, d.breach_fraction);
                write_u32_le(out, d.material_tag);
                write_u32_le(out, d.net_id);
                write_u64_le(out, d.debris_mesh_asset_id);
                write_f4_le(out, d.debris_color);
                write_f32_le(out, d.debris_metallic);
                write_f32_le(out, d.debris_roughness);
                write_u32_le(out, d.debris_collision_layer);
                write_u32_le(out, d.debris_collision_mask);
                write_u32_le(out, d.nav_obstacle_handle);
                write_f3_le(out, d.nav_bounds_min);
                write_f3_le(out, d.nav_bounds_max);
                write_u8(out, d.nav_breached ? 1u : 0u);
                write_u8(out, d.intact_mesh_hidden ? 1u : 0u);
                write_f3_le(out, d.pattern_half_extents);
                write_u64_le(out, d.pattern_seed);
                write_u8(out, d.pattern_anchor_bottom ? 1u : 0u);
                write_u32_le(out, d.chunk_count);
                for (float ch : d.chunk_health) {
                    write_f32_le(out, ch);
                }
                for (uint8_t br : d.chunk_broken) {
                    write_u8(out, br ? 1u : 0u);
                }
                write_u32_le(out, static_cast<uint32_t>(d.intact_chunk_entity_ids.size()));
                for (const EntityId& pid : d.intact_chunk_entity_ids) {
                    write_entity_id_le(out, pid);
                }
            }

            write_u32_le(out, static_cast<uint32_t>(de.debris_pool.size()));
            for (const auto& dp : de.debris_pool) {
                write_u64_le(out, dp.debris_id);
                write_entity_id_le(out, dp.debris_entity_id);
                write_entity_id_le(out, dp.source_entity_id);
                write_u32_le(out, dp.chunk_index);
                write_f32_le(out, dp.age_sec);
                write_f32_le(out, dp.lifetime_sec);
                write_f3_le(out, dp.half_extents);
                write_u32_le(out, dp.material_tag);
            }

            write_u32_le(out, de.max_foliage_bends);
            write_u32_le(out, de.max_surface_ripples);
            write_u32_le(out, de.next_bend_id);
            write_u32_le(out, de.next_ripple_id);
            write_f32_le(out, de.water_surface_y);

            write_u32_le(out, static_cast<uint32_t>(de.foliage_bends.size()));
            for (const auto& fb : de.foliage_bends) {
                write_f3_le(out, fb.pos);
                write_f3_le(out, fb.dir);
                write_f32_le(out, fb.radius);
                write_f32_le(out, fb.strength);
                write_f32_le(out, fb.decay_rate);
                write_f32_le(out, fb.age_sec);
                write_u32_le(out, fb.stamp_id);
            }

            write_u32_le(out, static_cast<uint32_t>(de.surface_ripples.size()));
            for (const auto& sr : de.surface_ripples) {
                write_f3_le(out, sr.origin);
                write_f32_le(out, sr.radius);
                write_f32_le(out, sr.max_radius);
                write_f32_le(out, sr.speed);
                write_f32_le(out, sr.wavelength);
                write_f32_le(out, sr.amplitude);
                write_f32_le(out, sr.decay);
                write_f32_le(out, sr.age_sec);
                write_u32_le(out, sr.ripple_id);
            }
        }
        if (emit_vfx_graphs && data.particles) {
            const auto& vgs = data.particles->vfx_graphs;
            write_u32_le(out, static_cast<uint32_t>(vgs.size()));
            for (const auto& vg : vgs) {
                write_entity_id_le(out, vg.entity_id);
                write_string_le(out, vg.entity_name);
                write_string_le(out, vg.source_uri);
                write_string_le(out, vg.asset_json);
                write_f3_le(out, vg.origin_pos);
                write_quat_le(out, vg.origin_rot);
                write_f32_le(out, vg.elapsed_sec);
                write_u32_le(out, vg.reload_generation);
                write_u32_le(out, vg.failed_reload_count);
                write_string_le(out, vg.last_reload_error);
                write_u8(out, vg.initialized ? 1u : 0u);
                write_u32_le(out, static_cast<uint32_t>(vg.stages.size()));
                for (const auto& st : vg.stages) {
                    const uint8_t ov_mask =
                        (st.live_override.has_spawn_rate_scale ? 1u : 0u) |
                        (st.live_override.has_curl_strength ? 2u : 0u) |
                        (st.live_override.has_soft_fade_dist ? 4u : 0u) |
                        (st.live_override.has_sub_emitters_enabled ? 8u : 0u);
                    write_u8(out, ov_mask);
                    write_f32_le(out, st.live_override.spawn_rate_scale);
                    write_f32_le(out, st.live_override.curl_strength);
                    write_f32_le(out, st.live_override.soft_fade_dist);
                    write_u8(out, st.live_override.sub_emitters_enabled ? 1u : 0u);
                    write_u32_le(out, st.ring_cursor);
                    write_u32_le(out, st.tick_index);
                    write_f32_le(out, st.elapsed_sec);
                    write_f32_le(out, st.spawn_accum);
                    write_f32_le(out, st.uv_scroll_offset);
                    write_u64_le(out, st.total_spawned);
                    write_u64_le(out, st.collision_count);
                    write_u64_le(out, st.sub_emit_count);
                    write_u32_le(out, st.alive_count);
                    write_u32_le(out, st.fired_burst_mask);
                    write_u32_le(out, st.texture_bindless_id);
                    write_u64_le(out, st.mesh_asset_id);

                    write_u32_le(out, static_cast<uint32_t>(st.particles.size()));
                    for (const auto& p : st.particles) {
                        write_f4_le(out, p.pos_age);
                        write_f4_le(out, p.vel_lifetime);
                        write_f4_le(out, p.color);
                        write_f4_le(out, p.size_rot_ang_flags);
                    }
                    write_u32_le(out, static_cast<uint32_t>(st.particle_depths.size()));
                    for (uint32_t d : st.particle_depths) write_u32_le(out, d);
                    write_u32_le(out, static_cast<uint32_t>(st.mesh_states.size()));
                    for (const auto& ms : st.mesh_states) {
                        write_quat_le(out, ms.rotation);
                        write_f3_le(out, ms.angular_vel);
                        write_f32_le(out, ms.scale);
                    }
                    write_u32_le(out, static_cast<uint32_t>(st.pending_bursts.size()));
                    for (const auto& pb : st.pending_bursts) {
                        write_u32_le(out, pb.count);
                        write_u32_le(out, pb.depth);
                        write_u8(out, pb.has_override_pos ? 1u : 0u);
                        write_f3_le(out, pb.override_pos);
                        write_u8(out, pb.has_inherited_vel ? 1u : 0u);
                        write_f3_le(out, pb.inherited_vel);
                        write_f32_le(out, pb.speed_scale);
                    }
                    write_u32_le(out, static_cast<uint32_t>(st.ribbon_points.size()));
                    for (const auto& rp : st.ribbon_points) {
                        write_f3_le(out, rp.position);
                        write_f32_le(out, rp.age);
                        write_f32_le(out, rp.max_age);
                    }
                }
            }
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
                bb_count > kMaxSaveBlackboardEntries ||
                !r.has_at_least(bb_count, 6u)) {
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

    // 6 & 7. Optional tagged trailing blocks ("SEQ1" and "DET2")
    bool seen_seq = false;
    bool seen_det2 = false;
    while (r.remaining() >= 4u) {
        const size_t saved_pos = r.pos;
        uint32_t tag = 0u;
        if (!r.read_u32_le(tag)) {
            r.pos = saved_pos;
            break;
        }
        if (tag == kSequenceSectionTag && !seen_seq) {
            seen_seq = true;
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
            continue;
        }
        if (tag == kDeterminismExtSectionTag && !seen_det2) {
            seen_det2 = true;
            uint32_t det2_ver = 0u;
            if (!r.read_u32_le(det2_ver) || (det2_ver < 1u || det2_ver > 3u) ||
                !r.read_u64_le(out.meta.prefab_spawn_seq) ||
                !r.read_u64_le(out.meta.physics_rng_state) ||
                !r.read_u64_le(out.meta.ai_rng_state) ||
                !r.read_u64_le(out.meta.script_rng_state)) {
                return fail("Corrupt DET2 header in save payload");
            }

            // 7a. Per-entity extensions
            uint32_t ext_ent_count = 0u;
            if (!r.read_u32_le(ext_ent_count) || ext_ent_count > out.entities.size()) {
                return fail("Invalid DET2 entity extension count");
            }
            for (uint32_t i = 0u; i < ext_ent_count; ++i) {
                uint32_t ei = 0u;
                uint8_t mask = 0u;
                if (!r.read_u32_le(ei) || ei >= out.entities.size() ||
                    !r.read_u8(mask) || (mask & ~kDet2EntValidMask) != 0u) {
                    return fail("Corrupt DET2 entity extension header");
                }
                SaveEntitySnapshot& ent = out.entities[ei];

                if ((mask & kDet2EntBitCc) != 0u) {
                    if (!ent.character_controller) {
                        return fail("DET2 CC extension on entity without character_controller");
                    }
                    auto& cc = *ent.character_controller;
                    cc.has_extended_cc_state = true;
                    uint32_t trig_n = 0u;
                    if (!r.read_f32_le(cc.controller_vy) ||
                        !r.read_f32_le(cc.yaw) ||
                        !r.read_entity_id_le(cc.ground_entity_id) ||
                        !r.read_f3_le(cc.last_ground_pos) ||
                        !r.read_quat_le(cc.last_ground_rot) ||
                        !r.read_bool(cc.has_last_ground_pose) ||
                        !r.read_u32_le(trig_n) || trig_n > kMaxSavePhysicsPairs ||
                        !r.has_at_least(trig_n, 40u)) {
                        return fail("Corrupt DET2 CC state");
                    }
                    cc.prev_triggers.resize(trig_n);
                    for (uint32_t ti = 0u; ti < trig_n; ++ti) {
                        if (!r.read_entity_id_le(cc.prev_triggers[ti].entity_id) ||
                            !r.read_f3_le(cc.prev_triggers[ti].normal) ||
                            !r.read_f3_le(cc.prev_triggers[ti].point)) {
                            return fail("Corrupt DET2 CC trigger overlap");
                        }
                    }
                }
                if ((mask & kDet2EntBitSkin) != 0u) {
                    if (!ent.skinned_mesh) {
                        return fail("DET2 Skinned extension on entity without skinned_mesh");
                    }
                    auto& sk = *ent.skinned_mesh;
                    bool has_ag = false;
                    if (!r.read_bool(has_ag)) return fail("Corrupt DET2 anim_graph flag");
                    if (has_ag) {
                        SaveAnimGraphState ag{};
                        uint32_t lcnt = 0u, pcnt = 0u, tb_cnt = 0u, fb_cnt = 0u;
                        if (!r.read_u32_le(ag.current_state) ||
                            !r.read_u32_le(ag.next_state) ||
                            !r.read_bool(ag.in_transition) ||
                            !r.read_f64_le(ag.current_time_sec) ||
                            !r.read_f64_le(ag.current_phase) ||
                            !r.read_f64_le(ag.next_time_sec) ||
                            !r.read_f64_le(ag.next_phase) ||
                            !r.read_f64_le(ag.transition_elapsed) ||
                            !r.read_f64_le(ag.transition_duration) ||
                            !r.read_u32_le(lcnt) || lcnt > kMaxSaveAnimLayers ||
                            !r.has_at_least(lcnt, 20u)) {
                            return fail("Corrupt DET2 anim_graph header");
                        }
                        ag.layers.resize(lcnt);
                        for (uint32_t li = 0u; li < lcnt; ++li) {
                            if (!r.read_f64_le(ag.layers[li].time_sec) ||
                                !r.read_f64_le(ag.layers[li].phase) ||
                                !r.read_f32_le(ag.layers[li].weight)) {
                                return fail("Corrupt DET2 anim_graph layer");
                            }
                        }
                        if (!r.read_u32_le(pcnt) || pcnt > kMaxSaveAnimParams ||
                            !r.has_at_least(pcnt, 10u)) {
                            return fail("Corrupt DET2 anim_graph param count");
                        }
                        ag.params.resize(pcnt);
                        for (uint32_t pi = 0u; pi < pcnt; ++pi) {
                            if (!r.read_f32_le(ag.params[pi].float_val) ||
                                !r.read_i32_le(ag.params[pi].int_val) ||
                                !r.read_bool(ag.params[pi].bool_val) ||
                                !r.read_bool(ag.params[pi].trigger_pending)) {
                                return fail("Corrupt DET2 anim_graph param");
                            }
                        }
                        if (!r.read_u32_le(tb_cnt) || tb_cnt > kMaxSaveAnimIks ||
                            !r.has_at_least(tb_cnt, 29u)) {
                            return fail("Corrupt DET2 anim_graph two_bone_iks count");
                        }
                        ag.two_bone_iks.resize(tb_cnt);
                        for (uint32_t ki = 0u; ki < tb_cnt; ++ki) {
                            if (!r.read_f3_le(ag.two_bone_iks[ki].target_pos) ||
                                !r.read_f3_le(ag.two_bone_iks[ki].pole_target) ||
                                !r.read_bool(ag.two_bone_iks[ki].has_pole_target) ||
                                !r.read_f32_le(ag.two_bone_iks[ki].weight)) {
                                return fail("Corrupt DET2 anim_graph two_bone_ik");
                            }
                        }
                        if (!r.read_u32_le(fb_cnt) || fb_cnt > kMaxSaveAnimIks ||
                            !r.has_at_least(fb_cnt, 16u)) {
                            return fail("Corrupt DET2 anim_graph fabrik_iks count");
                        }
                        ag.fabrik_iks.resize(fb_cnt);
                        for (uint32_t ki = 0u; ki < fb_cnt; ++ki) {
                            if (!r.read_f3_le(ag.fabrik_iks[ki].target_pos) ||
                                !r.read_f32_le(ag.fabrik_iks[ki].weight)) {
                                return fail("Corrupt DET2 anim_graph fabrik_ik");
                            }
                        }
                        sk.anim_graph = std::move(ag);
                    }
                    bool has_sm = false;
                    if (!r.read_bool(has_sm)) return fail("Corrupt DET2 state_machine flag");
                    if (has_sm) {
                        SaveAnimSmState sm{};
                        if (!read_anim_sm_le(r, sm)) return fail("Corrupt DET2 state_machine");
                        sk.state_machine = std::move(sm);
                    }
                    if (!r.read_bool(sk.use_state_machine)) return fail("Corrupt DET2 use_state_machine");
                    uint32_t lyr_sm_cnt = 0u;
                    if (!r.read_u32_le(lyr_sm_cnt) || lyr_sm_cnt > sk.layers.size()) {
                        return fail("Corrupt DET2 layer state_machine count");
                    }
                    for (uint32_t li = 0u; li < lyr_sm_cnt; ++li) {
                        uint32_t lidx = 0u;
                        SaveAnimSmState lsm{};
                        if (!r.read_u32_le(lidx) || lidx >= sk.layers.size() || !read_anim_sm_le(r, lsm)) {
                            return fail("Corrupt DET2 layer state_machine");
                        }
                        sk.layers[lidx].state_machine = std::move(lsm);
                    }
                    uint32_t mw_cnt = 0u, mo_cnt = 0u;
                    if (!r.read_u32_le(mw_cnt) || mw_cnt > kMaxSaveMorphTargets ||
                        !r.has_at_least(mw_cnt, 4u)) {
                        return fail("Corrupt DET2 morph_weights");
                    }
                    sk.morph_weights.resize(mw_cnt);
                    for (uint32_t mi = 0u; mi < mw_cnt; ++mi) {
                        if (!r.read_f32_le(sk.morph_weights[mi])) return fail("Corrupt DET2 morph weight");
                    }
                    if (!r.read_u32_le(mo_cnt) || mo_cnt > kMaxSaveMorphTargets ||
                        !r.has_at_least(mo_cnt, 8u)) {
                        return fail("Corrupt DET2 morph_overrides");
                    }
                    sk.morph_overrides.resize(mo_cnt);
                    for (uint32_t mi = 0u; mi < mo_cnt; ++mi) {
                        if (!r.read_u32_le(sk.morph_overrides[mi].target_index) ||
                            !r.read_f32_le(sk.morph_overrides[mi].weight)) {
                            return fail("Corrupt DET2 morph override");
                        }
                    }
                    if (!r.read_bool(sk.has_root_motion_state)) return fail("Corrupt DET2 root_motion flag");
                    if (sk.has_root_motion_state) {
                        if (!r.read_f3_le(sk.last_root_motion_pos) ||
                            !r.read_quat_le(sk.last_root_motion_rot) ||
                            !r.read_f3_le(sk.pending_root_motion_pos) ||
                            !r.read_quat_le(sk.pending_root_motion_rot)) {
                            return fail("Corrupt DET2 root_motion state");
                        }
                    }
                    uint32_t etb_cnt = 0u, efb_cnt = 0u;
                    if (!r.read_u32_le(etb_cnt) || etb_cnt > kMaxSaveAnimIks ||
                        !r.has_at_least(etb_cnt, 45u)) {
                        return fail("Corrupt DET2 entity two_bone_iks");
                    }
                    sk.two_bone_iks.resize(etb_cnt);
                    for (uint32_t ki = 0u; ki < etb_cnt; ++ki) {
                        auto& ik = sk.two_bone_iks[ki];
                        if (!r.read_u32_le(ik.root_joint) ||
                            !r.read_u32_le(ik.mid_joint) ||
                            !r.read_u32_le(ik.end_joint) ||
                            !r.read_f3_le(ik.target_pos) ||
                            !r.read_f3_le(ik.pole_target) ||
                            !r.read_bool(ik.use_pole_target) ||
                            !r.read_f32_le(ik.weight) ||
                            !r.read_f32_le(ik.max_extension_ratio)) {
                            return fail("Corrupt DET2 entity two_bone_ik");
                        }
                    }
                    if (!r.read_u32_le(efb_cnt) || efb_cnt > kMaxSaveAnimIks ||
                        !r.has_at_least(efb_cnt, 36u)) {
                        return fail("Corrupt DET2 entity fabrik_iks");
                    }
                    sk.fabrik_iks.resize(efb_cnt);
                    for (uint32_t ki = 0u; ki < efb_cnt; ++ki) {
                        auto& ik = sk.fabrik_iks[ki];
                        uint32_t jcnt = 0u, ccnt = 0u;
                        if (!r.read_u32_le(jcnt) || jcnt > 1024u || !r.has_at_least(jcnt, 4u)) {
                            return fail("Corrupt DET2 fabrik chain_joints");
                        }
                        ik.chain_joints.resize(jcnt);
                        for (uint32_t ji = 0u; ji < jcnt; ++ji) {
                            if (!r.read_u32_le(ik.chain_joints[ji])) return fail("Corrupt DET2 fabrik joint");
                        }
                        if (!r.read_f3_le(ik.target_pos) ||
                            !r.read_f32_le(ik.tolerance) ||
                            !r.read_u32_le(ik.max_iterations) ||
                            !r.read_f32_le(ik.weight) ||
                            !r.read_u32_le(ccnt) || ccnt > 1024u || !r.has_at_least(ccnt, 4u)) {
                            return fail("Corrupt DET2 fabrik params");
                        }
                        ik.max_cone_angles_deg.resize(ccnt);
                        for (uint32_t ci = 0u; ci < ccnt; ++ci) {
                            if (!r.read_f32_le(ik.max_cone_angles_deg[ci])) return fail("Corrupt DET2 fabrik cone");
                        }
                        if (!r.read_f32_le(ik.default_max_cone_angle_deg)) {
                            return fail("Corrupt DET2 fabrik default cone");
                        }
                    }
                }
                if ((mask & kDet2EntBitAudio) != 0u) {
                    if (!ent.audio_source) return fail("DET2 Audio extension without audio_source");
                    ent.audio_source->has_extended_audio_state = true;
                    if (!r.read_f64_le(ent.audio_source->playhead_frame) ||
                        !r.read_bool(ent.audio_source->logical_active)) {
                        return fail("Corrupt DET2 audio state");
                    }
                }
                if ((mask & kDet2EntBitScript) != 0u) {
                    if (!ent.script) return fail("DET2 Script extension without script");
                    auto& sc = *ent.script;
                    sc.has_extended_vm_state = true;
                    uint32_t er_cnt = 0u, sr_cnt = 0u, ds_cnt = 0u;
                    if (!r.read_u32_le(er_cnt) || er_cnt > kMaxSaveVmRegs || !r.has_at_least(er_cnt, 16u)) {
                        return fail("Corrupt DET2 script entity_regs");
                    }
                    sc.vm_entity_regs.resize(er_cnt);
                    for (uint32_t ri = 0u; ri < er_cnt; ++ri) {
                        if (!r.read_entity_id_le(sc.vm_entity_regs[ri])) return fail("Corrupt DET2 entity_reg");
                    }
                    if (!r.read_u32_le(sr_cnt) || sr_cnt > kMaxSaveVmRegs || !r.has_at_least(sr_cnt, 4u)) {
                        return fail("Corrupt DET2 script string_regs");
                    }
                    sc.vm_string_regs.resize(sr_cnt);
                    for (uint32_t ri = 0u; ri < sr_cnt; ++ri) {
                        if (!r.read_u32_le(sc.vm_string_regs[ri])) return fail("Corrupt DET2 string_reg");
                    }
                    if (!r.read_u32_le(ds_cnt) || ds_cnt > kMaxSaveVmStrings || !r.has_at_least(ds_cnt, 4u)) {
                        return fail("Corrupt DET2 script dynamic_strings");
                    }
                    sc.vm_dynamic_strings.resize(ds_cnt);
                    for (uint32_t si = 0u; si < ds_cnt; ++si) {
                        if (!r.read_string_le(sc.vm_dynamic_strings[si])) return fail("Corrupt DET2 dynamic_string");
                    }
                    if (!r.read_entity_id_le(sc.last_event_entity) ||
                        !r.read_f32_le(sc.last_event_float) ||
                        !r.read_u32_le(sc.last_event_str_idx) ||
                        !r.read_u32_le(sc.paused_pc) ||
                        !r.read_u32_le(sc.paused_node_id) ||
                        !r.read_bool(sc.is_paused)) {
                        return fail("Corrupt DET2 script extended fields");
                    }
                }
                if ((mask & kDet2EntBitAi) != 0u) {
                    if (!ent.ai_agent) return fail("DET2 AI extension without ai_agent");
                    ent.ai_agent->has_facing = true;
                    if (!r.read_f3_le(ent.ai_agent->facing)) return fail("Corrupt DET2 AI facing");
                }
                if ((mask & kDet2EntBitAdvAnim) != 0u) {
                    if (!ent.skinned_mesh) return fail("DET2 AdvAnim extension without skinned_mesh");
                    SaveAdvancedAnimState adv{};
                    if (!read_adv_anim_le(r, adv)) return fail("Corrupt DET2 advanced animation state");
                    ent.skinned_mesh->advanced_anim = std::move(adv);
                }
            }

            // 7b. Physics active pairs
            uint32_t pair_cnt = 0u;
            if (!r.read_u32_le(pair_cnt) || pair_cnt > kMaxSavePhysicsPairs || !r.has_at_least(pair_cnt, 61u)) {
                return fail("Corrupt DET2 physics_active_pairs");
            }
            out.physics_active_pairs.resize(pair_cnt);
            for (uint32_t pi = 0u; pi < pair_cnt; ++pi) {
                auto& ap = out.physics_active_pairs[pi];
                if (!r.read_entity_id_le(ap.entity_a) ||
                    !r.read_entity_id_le(ap.entity_b) ||
                    !r.read_f3_le(ap.normal) ||
                    !r.read_f3_le(ap.point) ||
                    !r.read_f32_le(ap.impulse) ||
                    !r.read_bool(ap.is_trigger)) {
                    return fail("Corrupt DET2 physics_active_pair entry");
                }
            }

            // 7c. Physics joints
            uint32_t joint_cnt = 0u;
            if (!r.read_u32_le(joint_cnt) || joint_cnt > kMaxSavePhysicsJoints || !r.has_at_least(joint_cnt, 194u)) {
                return fail("Corrupt DET2 physics_joints");
            }
            out.physics_joints.resize(joint_cnt);
            for (uint32_t ji = 0u; ji < joint_cnt; ++ji) {
                auto& j = out.physics_joints[ji];
                if (!r.read_u8(j.type) || j.type > 4u ||
                    !r.read_entity_id_le(j.entity_a) ||
                    !r.read_entity_id_le(j.entity_b) ||
                    !r.read_f3_le(j.local_anchor_a) ||
                    !r.read_f3_le(j.local_anchor_b) ||
                    !r.read_f3_le(j.local_axis_a) ||
                    !r.read_f3_le(j.local_axis_b) ||
                    !r.read_quat_le(j.reference_rotation) ||
                    !r.read_bool(j.use_current_relative_rotation) ||
                    !r.read_f32_le(j.desc_rest_length) ||
                    !r.read_f32_le(j.min_distance) ||
                    !r.read_f32_le(j.max_distance) ||
                    !r.read_bool(j.enable_limits) ||
                    !r.read_f32_le(j.lower_limit) ||
                    !r.read_f32_le(j.upper_limit) ||
                    !r.read_bool(j.enable_motor) ||
                    !r.read_f32_le(j.motor_target_velocity) ||
                    !r.read_f32_le(j.max_motor_force) ||
                    !r.read_f32_le(j.compliance) ||
                    !r.read_f32_le(j.damping) ||
                    !r.read_f32_le(j.break_force) ||
                    !r.read_bool(j.collide_connected) ||
                    !r.read_quat_le(j.q_ref) ||
                    !r.read_f32_le(j.rest_length) ||
                    !r.read_bool(j.broken) ||
                    !r.read_f32_le(j.lambda_lin[0]) || !r.read_f32_le(j.lambda_lin[1]) || !r.read_f32_le(j.lambda_lin[2]) ||
                    !r.read_f32_le(j.lambda_ang[0]) || !r.read_f32_le(j.lambda_ang[1]) || !r.read_f32_le(j.lambda_ang[2]) ||
                    !r.read_f32_le(j.lambda_limit) ||
                    !r.read_f32_le(j.lambda_motor)) {
                    return fail("Corrupt DET2 physics_joint entry");
                }
            }

            // 7d. Particles
            bool has_particles = false;
            if (!r.read_bool(has_particles)) return fail("Corrupt DET2 particles flag");
            if (has_particles) {
                SaveParticleSystemState ps{};
                uint32_t em_cnt = 0u, eb_cnt = 0u, nb_cnt = 0u;
                if (!r.read_u64_le(ps.session_rng_seed) ||
                    !r.read_u32_le(em_cnt) || em_cnt > kMaxSaveParticleEmitters ||
                    !r.has_at_least(em_cnt, 77u)) {
                    return fail("Corrupt DET2 particles header");
                }
                ps.emitters.resize(em_cnt);
                for (uint32_t i = 0u; i < em_cnt; ++i) {
                    auto& em = ps.emitters[i];
                    uint32_t pcnt = 0u, bcnt = 0u, rcnt = 0u;
                    if (!r.read_entity_id_le(em.entity_id) ||
                        !r.read_string_le(em.entity_name) ||
                        !r.read_u32_le(em.parent_cap) || em.parent_cap > kMaxSaveParticlesPerEmitter ||
                        !r.read_u32_le(em.sub_slots) || em.sub_slots > 8u ||
                        !r.read_u32_le(em.ring_cursor) ||
                        !r.read_u32_le(em.tick_index) ||
                        !r.read_f32_le(em.spawn_accum) ||
                        !r.read_f32_le(em.burst_timer) ||
                        !r.read_bool(em.initial_burst_done) ||
                        !r.read_u64_le(em.total_spawned) ||
                        !r.read_u64_le(em.sub_emits) ||
                        !r.read_u32_le(em.alive_count) ||
                        !r.read_u32_le(pcnt) || pcnt > kMaxSaveParticlesPerEmitter ||
                        !r.has_at_least(pcnt, 64u)) {
                        return fail("Corrupt DET2 particle emitter");
                    }
                    const uint64_t expected_slots =
                        static_cast<uint64_t>(em.parent_cap) * (1ULL + static_cast<uint64_t>(em.sub_slots));
                    if (expected_slots != static_cast<uint64_t>(pcnt) ||
                        (em.parent_cap == 0u ? em.ring_cursor != 0u : em.ring_cursor >= em.parent_cap) ||
                        em.alive_count > pcnt) {
                        return fail("Inconsistent DET2 particle emitter layout");
                    }
                    em.particles.resize(pcnt);
                    for (uint32_t pi = 0u; pi < pcnt; ++pi) {
                        if (!r.read_f4_le(em.particles[pi].pos_age) ||
                            !r.read_f4_le(em.particles[pi].vel_lifetime) ||
                            !r.read_f4_le(em.particles[pi].color) ||
                            !r.read_f4_le(em.particles[pi].size_rot_ang_flags)) {
                            return fail("Corrupt DET2 particle record");
                        }
                    }
                    if (!r.read_u32_le(bcnt) || bcnt > kMaxSavePendingEvents || !r.has_at_least(bcnt, 17u)) {
                        return fail("Corrupt DET2 emitter bursts");
                    }
                    em.pending_bursts.resize(bcnt);
                    for (uint32_t bi = 0u; bi < bcnt; ++bi) {
                        if (!read_particle_burst_le(r, em.pending_bursts[bi])) {
                            return fail("Corrupt DET2 emitter burst");
                        }
                    }
                    if (!r.read_u32_le(rcnt) || rcnt > kMaxSaveRibbonPoints || !r.has_at_least(rcnt, 20u)) {
                        return fail("Corrupt DET2 emitter ribbon points");
                    }
                    em.ribbon_points.resize(rcnt);
                    for (uint32_t ri = 0u; ri < rcnt; ++ri) {
                        if (!r.read_f3_le(em.ribbon_points[ri].position) ||
                            !r.read_f32_le(em.ribbon_points[ri].age) ||
                            !r.read_f32_le(em.ribbon_points[ri].max_age)) {
                            return fail("Corrupt DET2 ribbon point");
                        }
                    }
                }
                if (!r.read_u32_le(eb_cnt) || eb_cnt > kMaxSavePendingEvents || !r.has_at_least(eb_cnt, 33u)) {
                    return fail("Corrupt DET2 pre_sync_entity_bursts");
                }
                ps.pre_sync_entity_bursts.resize(eb_cnt);
                for (uint32_t i = 0u; i < eb_cnt; ++i) {
                    if (!r.read_entity_id_le(ps.pre_sync_entity_bursts[i].entity_id) ||
                        !read_particle_burst_le(r, ps.pre_sync_entity_bursts[i].burst)) {
                        return fail("Corrupt DET2 pre_sync_entity_burst");
                    }
                }
                if (!r.read_u32_le(nb_cnt) || nb_cnt > kMaxSavePendingEvents || !r.has_at_least(nb_cnt, 21u)) {
                    return fail("Corrupt DET2 pre_sync_name_bursts");
                }
                ps.pre_sync_name_bursts.resize(nb_cnt);
                for (uint32_t i = 0u; i < nb_cnt; ++i) {
                    if (!r.read_string_le(ps.pre_sync_name_bursts[i].entity_name) ||
                        !read_particle_burst_le(r, ps.pre_sync_name_bursts[i].burst)) {
                        return fail("Corrupt DET2 pre_sync_name_burst");
                    }
                }
                out.particles = std::move(ps);
            }

            // 7e. Crowd
            bool has_crowd = false;
            if (!r.read_bool(has_crowd)) return fail("Corrupt DET2 crowd flag");
            if (has_crowd) {
                SaveCrowdState cr{};
                uint32_t acnt = 0u;
                if (!r.read_u32_le(cr.max_agents) || cr.max_agents > kMaxSaveCrowdAgents ||
                    !r.read_u32_le(acnt) || acnt > kMaxSaveCrowdAgents ||
                    (acnt > 0u && acnt > cr.max_agents) ||
                    !r.has_at_least(acnt, 167u)) {
                    return fail("Corrupt DET2 crowd header");
                }
                cr.agents.resize(acnt);
                for (uint32_t i = 0u; i < acnt; ++i) {
                    auto& ag = cr.agents[i];
                    uint32_t wcnt = 0u, pcnt = 0u;
                    if (!r.read_u32_le(ag.handle) ||
                        (ag.handle != UINT32_MAX && ag.handle >= cr.max_agents) ||
                        !r.read_entity_id_le(ag.entity_id) ||
                        !r.read_string_le(ag.entity_name) ||
                        !r.read_f32_le(ag.radius) ||
                        !r.read_f32_le(ag.height) ||
                        !r.read_f32_le(ag.max_speed) ||
                        !r.read_f32_le(ag.max_acceleration) ||
                        !r.read_f32_le(ag.avoidance_horizon) ||
                        !r.read_f32_le(ag.separation_weight) ||
                        !r.read_f32_le(ag.arrival_tolerance) ||
                        !r.read_bool(ag.auto_replan) ||
                        !r.read_u32_le(ag.include_flags) ||
                        !r.read_u32_le(ag.exclude_flags) ||
                        !r.read_f3_le(ag.search_extents) ||
                        !r.read_bool(ag.allow_off_mesh_links) ||
                        !r.read_bool(ag.allow_partial_path) ||
                        !r.read_u32_le(ag.max_nodes_expanded) ||
                        !r.read_u8(ag.state) || ag.state > 4u ||
                        !r.read_f3_le(ag.position) ||
                        !r.read_f3_le(ag.velocity) ||
                        !r.read_f3_le(ag.desired_velocity) ||
                        !r.read_f3_le(ag.target) ||
                        !r.read_bool(ag.has_target) ||
                        !r.read_u64_le(ag.current_poly) ||
                        !r.read_u32_le(wcnt) || wcnt > kMaxSaveCrowdWaypoints ||
                        !r.has_at_least(wcnt, 21u)) {
                        return fail("Corrupt DET2 crowd agent");
                    }
                    ag.waypoints.resize(wcnt);
                    for (uint32_t wi = 0u; wi < wcnt; ++wi) {
                        if (!r.read_f3_le(ag.waypoints[wi].position) ||
                            !r.read_u64_le(ag.waypoints[wi].poly_ref) ||
                            !r.read_u8(ag.waypoints[wi].off_mesh_flags)) {
                            return fail("Corrupt DET2 crowd waypoint");
                        }
                    }
                    if (!r.read_u32_le(pcnt) || pcnt > kMaxSaveCrowdWaypoints || !r.has_at_least(pcnt, 8u)) {
                        return fail("Corrupt DET2 crowd corridor");
                    }
                    ag.poly_corridor.resize(pcnt);
                    for (uint32_t pi = 0u; pi < pcnt; ++pi) {
                        if (!r.read_u64_le(ag.poly_corridor[pi])) return fail("Corrupt DET2 crowd poly");
                    }
                    if (!r.read_f32_le(ag.path_total_length) ||
                        !r.read_bool(ag.path_partial) ||
                        !r.read_bool(ag.path_valid) ||
                        !r.read_u32_le(ag.waypoint_index) ||
                        ag.waypoint_index > ag.waypoints.size() ||
                        !r.read_u64_le(ag.last_nav_version) ||
                        !r.read_u32_le(ag.replan_count)) {
                        return fail("Corrupt DET2 crowd path meta");
                    }
                }
                out.crowd = std::move(cr);
            }

            // 7f. Input buffer
            bool has_ib = false;
            if (!r.read_bool(has_ib)) return fail("Corrupt DET2 input_buffer flag");
            if (has_ib) {
                SaveInputBufferState ib{};
                uint32_t ttl_cnt = 0u, ax_cnt = 0u;
                if (!r.read_f32_le(ib.buffer_window_sec) ||
                    !r.read_u32_le(ib.held_actions) ||
                    !r.read_u32_le(ib.pending_pressed) ||
                    !r.read_u32_le(ib.pending_released) ||
                    !r.read_u32_le(ib.step_just_pressed) ||
                    !r.read_u32_le(ib.step_just_released) ||
                    !r.read_u32_le(ib.buffered_press_active) ||
                    !r.read_u32_le(ttl_cnt) || ttl_cnt > 64u || !r.has_at_least(ttl_cnt, 4u)) {
                    return fail("Corrupt DET2 input_buffer header");
                }
                ib.buffered_press_ttl.resize(ttl_cnt);
                for (uint32_t i = 0u; i < ttl_cnt; ++i) {
                    if (!r.read_f32_le(ib.buffered_press_ttl[i])) return fail("Corrupt DET2 input_buffer ttl");
                }
                if (!r.read_u32_le(ax_cnt) || ax_cnt > 64u || !r.has_at_least(ax_cnt, 4u)) {
                    return fail("Corrupt DET2 input_buffer axes");
                }
                ib.axes.resize(ax_cnt);
                for (uint32_t i = 0u; i < ax_cnt; ++i) {
                    if (!r.read_f32_le(ib.axes[i])) return fail("Corrupt DET2 input_buffer axis");
                }
                if (!r.read_f2_le(ib.mouse_pos) ||
                    !r.read_u8(ib.held_mouse) ||
                    !r.read_u8(ib.pending_mouse_pressed) ||
                    !r.read_u8(ib.pending_mouse_released) ||
                    !r.read_u8(ib.step_mouse_pressed) ||
                    !r.read_u8(ib.step_mouse_released)) {
                    return fail("Corrupt DET2 input_buffer mouse");
                }
                auto read_u16_vec = [&](std::vector<uint16_t>& dst) -> bool {
                    uint32_t cnt = 0u;
                    if (!r.read_u32_le(cnt) || cnt > 512u || !r.has_at_least(cnt, 2u)) return false;
                    dst.resize(cnt);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        if (!r.read_u16_le(dst[i])) return false;
                    }
                    return true;
                };
                if (!read_u16_vec(ib.held_keys) ||
                    !read_u16_vec(ib.pending_key_pressed) ||
                    !read_u16_vec(ib.pending_key_released) ||
                    !read_u16_vec(ib.step_key_pressed) ||
                    !read_u16_vec(ib.step_key_released) ||
                    !r.read_u8(ib.key_mods) ||
                    !r.read_string_le(ib.pending_text_input) ||
                    !r.read_string_le(ib.step_text_input)) {
                    return fail("Corrupt DET2 input_buffer keys/text");
                }
                out.input_buffer = std::move(ib);
            }

            // 7g. AI pending sounds
            uint32_t snd_cnt = 0u;
            if (!r.read_u32_le(snd_cnt) || snd_cnt > kMaxSavePendingEvents || !r.has_at_least(snd_cnt, 40u)) {
                return fail("Corrupt DET2 ai_pending_sounds");
            }
            out.ai_pending_sounds.resize(snd_cnt);
            for (uint32_t i = 0u; i < snd_cnt; ++i) {
                auto& s = out.ai_pending_sounds[i];
                if (!r.read_f3_le(s.position) ||
                    !r.read_f32_le(s.loudness) ||
                    !r.read_entity_id_le(s.source_id) ||
                    !r.read_string_le(s.tag) ||
                    !r.read_u32_le(s.team_id)) {
                    return fail("Corrupt DET2 ai_pending_sound entry");
                }
            }

            // 7h. Script pending events
            uint32_t ev_cnt = 0u;
            if (!r.read_u32_le(ev_cnt) || ev_cnt > kMaxSavePendingEvents || !r.has_at_least(ev_cnt, 28u)) {
                return fail("Corrupt DET2 script_pending_events");
            }
            out.script_pending_events.resize(ev_cnt);
            for (uint32_t i = 0u; i < ev_cnt; ++i) {
                auto& ev = out.script_pending_events[i];
                if (!r.read_string_le(ev.event_name) ||
                    !r.read_entity_id_le(ev.source_id) ||
                    !r.read_f32_le(ev.float_arg) ||
                    !r.read_string_le(ev.string_arg)) {
                    return fail("Corrupt DET2 script_pending_event entry");
                }
            }

            // 7i. Plugin states
            uint32_t pl_cnt = 0u;
            if (!r.read_u32_le(pl_cnt) || pl_cnt > kMaxSavePluginStates || !r.has_at_least(pl_cnt, 8u)) {
                return fail("Corrupt DET2 plugin_states");
            }
            out.plugin_states.resize(pl_cnt);
            for (uint32_t i = 0u; i < pl_cnt; ++i) {
                auto& ps = out.plugin_states[i];
                uint32_t dlen = 0u;
                if (!r.read_string_le(ps.plugin_name) ||
                    !r.read_u32_le(dlen) || dlen > kMaxSaveBlobBytes || !r.has_at_least(dlen, 1u)) {
                    return fail("Corrupt DET2 plugin_state entry");
                }
                ps.data.resize(dlen);
                if (dlen > 0u && !r.read_bytes(ps.data.data(), dlen)) {
                    return fail("Truncated DET2 plugin_state bytes");
                }
            }

            // 7j. Rank 12 v2 cinematic sequence state & Rank 16 LWC WorldOriginState
            uint32_t det2_feat_bits = 0u;
            if (det2_ver == 2u) {
                det2_feat_bits = kDet2FeatBitV2Sequence;
            } else if (det2_ver >= 3u) {
                if (!r.read_u32_le(det2_feat_bits) || (det2_feat_bits & ~kDet2FeatValidMask) != 0u) {
                    return fail("Invalid or unsupported DET2 v3 feature bitmask");
                }
            }
            if ((det2_feat_bits & kDet2FeatBitV2Sequence) != 0u) {
                if (!out.meta.active_sequence.has_value()) {
                    return fail("DET2 v2 sequence extension present without active_sequence");
                }
                SaveSequenceState& sq = *out.meta.active_sequence;
                uint32_t sub_cnt = 0u;
                if (!r.read_u32_le(sq.schema_version) || sq.schema_version == 0u || sq.schema_version > 2u ||
                    !r.read_bool(sq.has_cinematic_post) ||
                    !r.read_f32_le(sq.post_exposure) ||
                    !r.read_f32_le(sq.post_dof_focus_dist) ||
                    !r.read_f32_le(sq.post_dof_aperture) ||
                    !r.read_f32_le(sq.post_dof_focal_length) ||
                    !r.read_f32_le(sq.post_bloom_intensity) ||
                    !r.read_f32_le(sq.post_letterbox_aspect) ||
                    !r.read_f32_le(sq.post_fade_rgba.x) ||
                    !r.read_f32_le(sq.post_fade_rgba.y) ||
                    !r.read_f32_le(sq.post_fade_rgba.z) ||
                    !r.read_f32_le(sq.post_fade_rgba.w) ||
                    !r.read_u32_le(sub_cnt) || sub_cnt > kMaxSaveSequenceSubtitles || !r.has_at_least(sub_cnt, 32u)) {
                    return fail("Corrupt DET2 v2 sequence post/subtitle header");
                }
                sq.active_subtitles.resize(sub_cnt);
                for (uint32_t i = 0u; i < sub_cnt; ++i) {
                    auto& sub = sq.active_subtitles[i];
                    if (!r.read_f32_le(sub.start_sec) ||
                        !r.read_f32_le(sub.end_sec) ||
                        !r.read_string_le(sub.speaker) ||
                        !r.read_string_le(sub.text) ||
                        !r.read_f32_le(sub.color.x) ||
                        !r.read_f32_le(sub.color.y) ||
                        !r.read_f32_le(sub.color.z) ||
                        !r.read_f32_le(sub.color.w)) {
                        return fail("Corrupt DET2 v2 sequence subtitle entry");
                    }
                }
                uint32_t mp_cnt = 0u;
                if (!r.read_u32_le(mp_cnt) || mp_cnt > kMaxSaveSequenceParams || !r.has_at_least(mp_cnt, 25u)) {
                    return fail("Corrupt DET2 v2 sequence material_params header");
                }
                sq.active_material_params.resize(mp_cnt);
                for (uint32_t i = 0u; i < mp_cnt; ++i) {
                    auto& mp = sq.active_material_params[i];
                    if (!r.read_string_le(mp.target_entity) ||
                        !r.read_string_le(mp.param_name) ||
                        !r.read_u8(mp.value_kind) ||
                        (mp.value_kind != 0u && mp.value_kind != 2u && mp.value_kind != 3u) ||
                        !r.read_f32_le(mp.value.x) ||
                        !r.read_f32_le(mp.value.y) ||
                        !r.read_f32_le(mp.value.z) ||
                        !r.read_f32_le(mp.value.w)) {
                        return fail("Corrupt DET2 v2 sequence material_param entry");
                    }
                }
                uint32_t ab_cnt = 0u;
                if (!r.read_u32_le(ab_cnt) || ab_cnt > kMaxSaveSequenceAnimBlends || !r.has_at_least(ab_cnt, 31u)) {
                    return fail("Corrupt DET2 v2 sequence anim_blends header");
                }
                sq.active_anim_blends.resize(ab_cnt);
                for (uint32_t i = 0u; i < ab_cnt; ++i) {
                    auto& ab = sq.active_anim_blends[i];
                    if (!r.read_string_le(ab.target_entity) ||
                        !r.read_u32_le(ab.clip_index) ||
                        !r.read_bool(ab.has_clip) ||
                        !r.read_f32_le(ab.clip_time_sec) ||
                        !r.read_u32_le(ab.layer_index) ||
                        !r.read_f32_le(ab.layer_weight) ||
                        !r.read_string_le(ab.param_name) ||
                        !r.read_f32_le(ab.param_value) ||
                        !r.read_bool(ab.has_param) ||
                        !r.read_u32_le(ab.morph_index) ||
                        !r.read_f32_le(ab.morph_weight) ||
                        !r.read_bool(ab.has_morph)) {
                        return fail("Corrupt DET2 v2 sequence anim_blend entry");
                    }
                }
            }
            if ((det2_feat_bits & kDet2FeatBitWorldOrigin) != 0u) {
                SaveWorldOriginState wo{};
                if (!r.read_f64_le(wo.origin_x) ||
                    !r.read_f64_le(wo.origin_y) ||
                    !r.read_f64_le(wo.origin_z) ||
                    !r.read_i64_le(wo.sector_x) ||
                    !r.read_i64_le(wo.sector_y) ||
                    !r.read_i64_le(wo.sector_z) ||
                    !r.read_f64_le(wo.sector_size_m) ||
                    !r.read_f64_le(wo.rebase_threshold_m) ||
                    !r.read_u64_le(wo.rebase_count) ||
                    !r.read_f64_le(wo.rebase_delta_x) ||
                    !r.read_f64_le(wo.rebase_delta_y) ||
                    !r.read_f64_le(wo.rebase_delta_z) ||
                    !r.read_bool(wo.rebase_y) ||
                    !r.read_bool(wo.auto_rebase_enabled)) {
                    return fail("Corrupt DET2 WorldOriginState block");
                }
                out.meta.world_origin = wo;
            }
            if ((det2_feat_bits & kDet2FeatBitDestructionEnv) != 0u) {
                SaveDestructionEnvState de{};
                uint32_t d_cnt = 0u;
                if (!r.read_u32_le(de.max_active_debris) ||
                    de.max_active_debris == 0u || de.max_active_debris > kMaxSaveDebris ||
                    !r.read_f32_le(de.debris_lifetime_sec) ||
                    !r.read_u64_le(de.next_event_id) ||
                    !r.read_u64_le(de.next_debris_id) ||
                    !r.read_u32_le(d_cnt) || d_cnt > kMaxSaveDestructibles ||
                    !r.has_at_least(d_cnt, 160u)) {
                    return fail("Corrupt DET2 DestructionEnv header");
                }
                de.destructibles.resize(d_cnt);
                for (uint32_t i = 0u; i < d_cnt; ++i) {
                    auto& d = de.destructibles[i];
                    if (!r.read_entity_id_le(d.source_entity_id) ||
                        !r.read_f3_le(d.anchor_pos) ||
                        !r.read_quat_le(d.anchor_rot) ||
                        !r.read_f32_le(d.health) ||
                        !r.read_f32_le(d.max_health) ||
                        !r.read_f32_le(d.fracture_threshold) ||
                        !r.read_f32_le(d.blast_impulse_scale) ||
                        !r.read_f32_le(d.total_mass) ||
                        !r.read_f32_le(d.breach_fraction) ||
                        !r.read_u32_le(d.material_tag) ||
                        !r.read_u32_le(d.net_id) ||
                        !r.read_u64_le(d.debris_mesh_asset_id) ||
                        !r.read_f4_le(d.debris_color) ||
                        !r.read_f32_le(d.debris_metallic) ||
                        !r.read_f32_le(d.debris_roughness) ||
                        !r.read_u32_le(d.debris_collision_layer) ||
                        !r.read_u32_le(d.debris_collision_mask) ||
                        !r.read_u32_le(d.nav_obstacle_handle) ||
                        !r.read_f3_le(d.nav_bounds_min) ||
                        !r.read_f3_le(d.nav_bounds_max) ||
                        !r.read_bool(d.nav_breached) ||
                        !r.read_bool(d.intact_mesh_hidden) ||
                        !r.read_f3_le(d.pattern_half_extents) ||
                        !r.read_u64_le(d.pattern_seed) ||
                        !r.read_bool(d.pattern_anchor_bottom) ||
                        !r.read_u32_le(d.chunk_count) ||
                        d.chunk_count < 2u || d.chunk_count > kMaxSaveFractureChunks ||
                        !r.has_at_least(d.chunk_count, 5u)) {
                        return fail("Corrupt DET2 destructible entry");
                    }
                    d.chunk_health.resize(d.chunk_count);
                    for (uint32_t ci = 0u; ci < d.chunk_count; ++ci) {
                        if (!r.read_f32_le(d.chunk_health[ci])) {
                            return fail("Corrupt DET2 destructible chunk_health");
                        }
                    }
                    d.chunk_broken.resize(d.chunk_count);
                    for (uint32_t ci = 0u; ci < d.chunk_count; ++ci) {
                        uint8_t br = 0u;
                        if (!r.read_u8(br) || br > 1u) {
                            return fail("Corrupt DET2 destructible chunk_broken");
                        }
                        d.chunk_broken[ci] = br;
                    }
                    uint32_t proxy_cnt = 0u;
                    if (!r.read_u32_le(proxy_cnt) || proxy_cnt > kMaxSaveFractureChunks ||
                        !r.has_at_least(proxy_cnt, 16u)) {
                        return fail("Corrupt DET2 intact_chunk_entity_ids count");
                    }
                    d.intact_chunk_entity_ids.resize(proxy_cnt);
                    for (uint32_t pi = 0u; pi < proxy_cnt; ++pi) {
                        if (!r.read_entity_id_le(d.intact_chunk_entity_ids[pi])) {
                            return fail("Corrupt DET2 intact_chunk_entity_id");
                        }
                    }
                }

                uint32_t dp_cnt = 0u;
                if (!r.read_u32_le(dp_cnt) || dp_cnt > de.max_active_debris ||
                    !r.has_at_least(dp_cnt, 68u)) {
                    return fail("Corrupt DET2 debris_pool count");
                }
                de.debris_pool.resize(dp_cnt);
                for (uint32_t i = 0u; i < dp_cnt; ++i) {
                    auto& dp = de.debris_pool[i];
                    if (!r.read_u64_le(dp.debris_id) ||
                        !r.read_entity_id_le(dp.debris_entity_id) ||
                        !r.read_entity_id_le(dp.source_entity_id) ||
                        !r.read_u32_le(dp.chunk_index) ||
                        !r.read_f32_le(dp.age_sec) ||
                        !r.read_f32_le(dp.lifetime_sec) ||
                        !r.read_f3_le(dp.half_extents) ||
                        !r.read_u32_le(dp.material_tag)) {
                        return fail("Corrupt DET2 debris_pool entry");
                    }
                }

                uint32_t fb_cnt = 0u;
                if (!r.read_u32_le(de.max_foliage_bends) ||
                    de.max_foliage_bends == 0u || de.max_foliage_bends > kMaxSaveFoliageBends ||
                    !r.read_u32_le(de.max_surface_ripples) ||
                    de.max_surface_ripples == 0u || de.max_surface_ripples > kMaxSaveSurfaceRipples ||
                    !r.read_u32_le(de.next_bend_id) ||
                    !r.read_u32_le(de.next_ripple_id) ||
                    !r.read_f32_le(de.water_surface_y) ||
                    !r.read_u32_le(fb_cnt) || fb_cnt > de.max_foliage_bends ||
                    !r.has_at_least(fb_cnt, 44u)) {
                    return fail("Corrupt DET2 environment interaction header");
                }
                de.foliage_bends.resize(fb_cnt);
                for (uint32_t i = 0u; i < fb_cnt; ++i) {
                    auto& fb = de.foliage_bends[i];
                    if (!r.read_f3_le(fb.pos) ||
                        !r.read_f3_le(fb.dir) ||
                        !r.read_f32_le(fb.radius) ||
                        !r.read_f32_le(fb.strength) ||
                        !r.read_f32_le(fb.decay_rate) ||
                        !r.read_f32_le(fb.age_sec) ||
                        !r.read_u32_le(fb.stamp_id)) {
                        return fail("Corrupt DET2 foliage_bend entry");
                    }
                }

                uint32_t sr_cnt = 0u;
                if (!r.read_u32_le(sr_cnt) || sr_cnt > de.max_surface_ripples ||
                    !r.has_at_least(sr_cnt, 44u)) {
                    return fail("Corrupt DET2 surface_ripples count");
                }
                de.surface_ripples.resize(sr_cnt);
                for (uint32_t i = 0u; i < sr_cnt; ++i) {
                    auto& sr = de.surface_ripples[i];
                    if (!r.read_f3_le(sr.origin) ||
                        !r.read_f32_le(sr.radius) ||
                        !r.read_f32_le(sr.max_radius) ||
                        !r.read_f32_le(sr.speed) ||
                        !r.read_f32_le(sr.wavelength) ||
                        !r.read_f32_le(sr.amplitude) ||
                        !r.read_f32_le(sr.decay) ||
                        !r.read_f32_le(sr.age_sec) ||
                        !r.read_u32_le(sr.ripple_id)) {
                        return fail("Corrupt DET2 surface_ripple entry");
                    }
                }
                out.destruction_env = std::move(de);
            }
            if ((det2_feat_bits & kDet2FeatBitVfxGraphs) != 0u) {
                if (!out.particles.has_value()) {
                    out.particles.emplace();
                }
                uint32_t vg_cnt = 0u;
                if (!r.read_u32_le(vg_cnt) || vg_cnt > kMaxSaveVfxGraphs || !r.has_at_least(vg_cnt, 64u)) {
                    return fail("Corrupt DET2 vfx_graphs count");
                }
                auto& vgs = out.particles->vfx_graphs;
                vgs.resize(vg_cnt);
                for (uint32_t vi = 0u; vi < vg_cnt; ++vi) {
                    auto& vg = vgs[vi];
                    uint32_t st_cnt = 0u;
                    if (!r.read_entity_id_le(vg.entity_id) ||
                        !r.read_string_le(vg.entity_name) ||
                        !r.read_string_le(vg.source_uri) ||
                        !r.read_string_le(vg.asset_json) ||
                        !r.read_f3_le(vg.origin_pos) ||
                        !r.read_quat_le(vg.origin_rot) ||
                        !r.read_f32_le(vg.elapsed_sec) ||
                        !r.read_u32_le(vg.reload_generation) ||
                        !r.read_u32_le(vg.failed_reload_count) ||
                        !r.read_string_le(vg.last_reload_error) ||
                        !r.read_bool(vg.initialized) ||
                        !r.read_u32_le(st_cnt) || st_cnt > kMaxSaveVfxStages ||
                        !r.has_at_least(st_cnt, 64u)) {
                        return fail("Corrupt DET2 vfx_graph header");
                    }
                    vg.stages.resize(st_cnt);
                    for (uint32_t si = 0u; si < st_cnt; ++si) {
                        auto& st = vg.stages[si];
                        uint8_t ov_mask = 0u;
                        uint32_t p_cnt = 0u;
                        uint32_t d_cnt = 0u;
                        uint32_t m_cnt = 0u;
                        uint32_t pb_cnt = 0u;
                        uint32_t rp_cnt = 0u;
                        if (!r.read_u8(ov_mask) || (ov_mask & ~0x0Fu) != 0u ||
                            !r.read_f32_le(st.live_override.spawn_rate_scale) ||
                            !r.read_f32_le(st.live_override.curl_strength) ||
                            !r.read_f32_le(st.live_override.soft_fade_dist) ||
                            !r.read_bool(st.live_override.sub_emitters_enabled) ||
                            !r.read_u32_le(st.ring_cursor) ||
                            !r.read_u32_le(st.tick_index) ||
                            !r.read_f32_le(st.elapsed_sec) ||
                            !r.read_f32_le(st.spawn_accum) ||
                            !r.read_f32_le(st.uv_scroll_offset) ||
                            !r.read_u64_le(st.total_spawned) ||
                            !r.read_u64_le(st.collision_count) ||
                            !r.read_u64_le(st.sub_emit_count) ||
                            !r.read_u32_le(st.alive_count) ||
                            !r.read_u32_le(st.fired_burst_mask) ||
                            !r.read_u32_le(st.texture_bindless_id) ||
                            !r.read_u64_le(st.mesh_asset_id)) {
                            return fail("Corrupt DET2 vfx_graph stage header");
                        }
                        st.live_override.has_spawn_rate_scale = (ov_mask & 1u) != 0u;
                        st.live_override.has_curl_strength = (ov_mask & 2u) != 0u;
                        st.live_override.has_soft_fade_dist = (ov_mask & 4u) != 0u;
                        st.live_override.has_sub_emitters_enabled = (ov_mask & 8u) != 0u;

                        if (!r.read_u32_le(p_cnt) || p_cnt > kMaxSaveParticlesPerEmitter ||
                            !r.has_at_least(p_cnt, 64u)) {
                            return fail("Corrupt DET2 vfx_graph particles count");
                        }
                        st.particles.resize(p_cnt);
                        for (uint32_t pi = 0u; pi < p_cnt; ++pi) {
                            if (!r.read_f4_le(st.particles[pi].pos_age) ||
                                !r.read_f4_le(st.particles[pi].vel_lifetime) ||
                                !r.read_f4_le(st.particles[pi].color) ||
                                !r.read_f4_le(st.particles[pi].size_rot_ang_flags)) {
                                return fail("Corrupt DET2 vfx_graph particle record");
                            }
                        }
                        if (!r.read_u32_le(d_cnt) || d_cnt > kMaxSaveParticlesPerEmitter ||
                            !r.has_at_least(d_cnt, 4u)) {
                            return fail("Corrupt DET2 vfx_graph particle_depths count");
                        }
                        st.particle_depths.resize(d_cnt);
                        for (uint32_t di = 0u; di < d_cnt; ++di) {
                            if (!r.read_u32_le(st.particle_depths[di])) {
                                return fail("Corrupt DET2 vfx_graph particle_depth");
                            }
                        }
                        if (!r.read_u32_le(m_cnt) || m_cnt > kMaxSaveParticlesPerEmitter ||
                            !r.has_at_least(m_cnt, 32u)) {
                            return fail("Corrupt DET2 vfx_graph mesh_states count");
                        }
                        st.mesh_states.resize(m_cnt);
                        for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                            if (!r.read_quat_le(st.mesh_states[mi].rotation) ||
                                !r.read_f3_le(st.mesh_states[mi].angular_vel) ||
                                !r.read_f32_le(st.mesh_states[mi].scale)) {
                                return fail("Corrupt DET2 vfx_graph mesh_state");
                            }
                        }
                        if (!r.read_u32_le(pb_cnt) || pb_cnt > kMaxSavePendingEvents ||
                            !r.has_at_least(pb_cnt, 38u)) {
                            return fail("Corrupt DET2 vfx_graph pending_bursts count");
                        }
                        st.pending_bursts.resize(pb_cnt);
                        for (uint32_t bi = 0u; bi < pb_cnt; ++bi) {
                            auto& pb = st.pending_bursts[bi];
                            if (!r.read_u32_le(pb.count) ||
                                !r.read_u32_le(pb.depth) ||
                                !r.read_bool(pb.has_override_pos) ||
                                !r.read_f3_le(pb.override_pos) ||
                                !r.read_bool(pb.has_inherited_vel) ||
                                !r.read_f3_le(pb.inherited_vel) ||
                                !r.read_f32_le(pb.speed_scale)) {
                                return fail("Corrupt DET2 vfx_graph pending_burst");
                            }
                        }
                        if (!r.read_u32_le(rp_cnt) || rp_cnt > kMaxSaveRibbonPoints ||
                            !r.has_at_least(rp_cnt, 20u)) {
                            return fail("Corrupt DET2 vfx_graph ribbon_points count");
                        }
                        st.ribbon_points.resize(rp_cnt);
                        for (uint32_t ri = 0u; ri < rp_cnt; ++ri) {
                            auto& rp = st.ribbon_points[ri];
                            if (!r.read_f3_le(rp.position) ||
                                !r.read_f32_le(rp.age) ||
                                !r.read_f32_le(rp.max_age)) {
                                return fail("Corrupt DET2 vfx_graph ribbon_point");
                            }
                        }
                    }
                }
            }
            continue;
        }
        r.pos = saved_pos;
        break;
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

JsonValue f4_to_json(Float4 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(static_cast<double>(canonical_f32(v.x)));
    arr.push_back(static_cast<double>(canonical_f32(v.y)));
    arr.push_back(static_cast<double>(canonical_f32(v.z)));
    arr.push_back(static_cast<double>(canonical_f32(v.w)));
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

bool json_to_f4(const JsonValue* v, Float4& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 4u) return false;
    return json_to_f32(&v->array_val[0], out.x) &&
           json_to_f32(&v->array_val[1], out.y) &&
           json_to_f32(&v->array_val[2], out.z) &&
           json_to_f32(&v->array_val[3], out.w);
}

JsonValue anim_sm_to_json(const SaveAnimSmState& sm) {
    JsonValue o = JsonValue::make_object();
    o.set("current_state", sm.current_state);
    o.set("current_time", static_cast<double>(canonical_f32(sm.current_time)));
    o.set("in_transition", sm.in_transition);
    o.set("next_state", sm.next_state);
    o.set("next_time", static_cast<double>(canonical_f32(sm.next_time)));
    o.set("transition_duration", static_cast<double>(canonical_f32(sm.transition_duration)));
    o.set("transition_elapsed", static_cast<double>(canonical_f32(sm.transition_elapsed)));
    JsonValue jp = JsonValue::make_array();
    for (const auto& p : sm.params) {
        JsonValue po = JsonValue::make_object();
        po.set("name", p.name);
        po.set("type", static_cast<uint32_t>(p.type));
        po.set("bool_val", p.bool_val);
        po.set("float_val", static_cast<double>(canonical_f32(p.float_val)));
        po.set("trigger_pending", p.trigger_pending);
        jp.push_back(std::move(po));
    }
    o.set("params", std::move(jp));
    return o;
}

bool json_to_anim_sm(const JsonValue* v, SaveAnimSmState& sm) {
    if (!v || !v->is_object()) return false;
    if (!json_to_u32(v->find("current_state"), sm.current_state) ||
        !json_to_f32(v->find("current_time"), sm.current_time) ||
        !json_to_bool(v->find("in_transition"), sm.in_transition) ||
        !json_to_u32(v->find("next_state"), sm.next_state) ||
        !json_to_f32(v->find("next_time"), sm.next_time) ||
        !json_to_f32(v->find("transition_duration"), sm.transition_duration) ||
        !json_to_f32(v->find("transition_elapsed"), sm.transition_elapsed)) {
        return false;
    }
    if (const JsonValue* jp = v->find("params")) {
        if (!jp->is_array() || jp->array_val.size() > kMaxSaveAnimParams) return false;
        sm.params.resize(jp->array_val.size());
        for (size_t i = 0u; i < jp->array_val.size(); ++i) {
            const JsonValue& po = jp->array_val[i];
            uint32_t pt = 0u;
            if (!po.is_object() ||
                !json_to_str(po.find("name"), sm.params[i].name) ||
                !json_to_u32(po.find("type"), pt) || pt > 2u ||
                !json_to_bool(po.find("bool_val"), sm.params[i].bool_val) ||
                !json_to_f32(po.find("float_val"), sm.params[i].float_val) ||
                !json_to_bool(po.find("trigger_pending"), sm.params[i].trigger_pending)) {
                return false;
            }
            sm.params[i].type = static_cast<uint8_t>(pt);
        }
    }
    return true;
}

JsonValue burst_to_json(const SaveParticleBurst& b) {
    JsonValue o = JsonValue::make_object();
    o.set("count", b.count);
    o.set("has_override_pos", b.has_override_pos);
    o.set("override_pos", f3_to_json(b.override_pos));
    return o;
}

bool json_to_burst(const JsonValue* v, SaveParticleBurst& b) {
    if (!v || !v->is_object()) return false;
    return json_to_u32(v->find("count"), b.count) &&
           json_to_bool(v->find("has_override_pos"), b.has_override_pos) &&
           json_to_f3(v->find("override_pos"), b.override_pos);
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

// --- Rank 8 Advanced Animation JSON Codec ---

JsonValue motion_matcher_to_json(const SaveMotionMatcherState& m) {
    JsonValue o = JsonValue::make_object();
    o.set("enabled", m.enabled);
    o.set("blend_weight", static_cast<double>(canonical_f32(m.blend_weight)));
    o.set("current_clip_index", m.current_clip_index);
    o.set("current_db_frame_index", m.current_db_frame_index);
    o.set("current_time_sec", static_cast<double>(canonical_f32(m.current_time_sec)));
    o.set("current_looping", m.current_looping);
    o.set("current_left_planted", m.current_left_planted);
    o.set("current_right_planted", m.current_right_planted);
    o.set("time_since_last_search", static_cast<double>(canonical_f32(m.time_since_last_search)));
    o.set("search_interval_sec", static_cast<double>(canonical_f32(m.search_interval_sec)));
    o.set("continue_cost_bias", static_cast<double>(canonical_f32(m.continue_cost_bias)));
    o.set("required_tag_mask", m.required_tag_mask);
    o.set("allowed_tag_mask", m.allowed_tag_mask);
    o.set("desired_velocity_world", f3_to_json(m.desired_velocity_world));
    o.set("desired_facing_world", f3_to_json(m.desired_facing_world));
    o.set("weight_traj_pos", static_cast<double>(canonical_f32(m.weight_traj_pos)));
    o.set("weight_traj_dir", static_cast<double>(canonical_f32(m.weight_traj_dir)));
    o.set("weight_pose_pos", static_cast<double>(canonical_f32(m.weight_pose_pos)));
    o.set("weight_pose_vel", static_cast<double>(canonical_f32(m.weight_pose_vel)));
    o.set("weight_hip_vel", static_cast<double>(canonical_f32(m.weight_hip_vel)));
    o.set("use_inertialization", m.use_inertialization);
    o.set("inertialize_half_life_sec", static_cast<double>(canonical_f32(m.inertialize_half_life_sec)));
    o.set("total_searches", m.total_searches);
    o.set("total_cuts", m.total_cuts);
    o.set("last_search_cost", static_cast<double>(canonical_f32(m.last_search_cost)));
    o.set("last_pruned_ratio", static_cast<double>(canonical_f32(m.last_pruned_ratio)));
    o.set("pred_vel_xz", f2_to_json(m.pred_vel_xz));
    o.set("pred_acc_xz", f2_to_json(m.pred_acc_xz));
    o.set("pred_facing_yaw", static_cast<double>(canonical_f32(m.pred_facing_yaw)));
    o.set("pred_yaw_vel", static_cast<double>(canonical_f32(m.pred_yaw_vel)));
    o.set("pred_vel_half_life", static_cast<double>(canonical_f32(m.pred_vel_half_life)));
    o.set("pred_facing_half_life", static_cast<double>(canonical_f32(m.pred_facing_half_life)));
    o.set("foot_lock_enabled", m.foot_lock_enabled);
    o.set("fl_left_hip", m.fl_left_hip); o.set("fl_left_knee", m.fl_left_knee); o.set("fl_left_ankle", m.fl_left_ankle);
    o.set("fl_right_hip", m.fl_right_hip); o.set("fl_right_knee", m.fl_right_knee); o.set("fl_right_ankle", m.fl_right_ankle);
    o.set("fl_left_pole", f3_to_json(m.fl_left_pole));
    o.set("fl_right_pole", f3_to_json(m.fl_right_pole));
    o.set("fl_unlock_blend_sec", static_cast<double>(canonical_f32(m.fl_unlock_blend_sec)));
    o.set("fl_max_stretch_m", static_cast<double>(canonical_f32(m.fl_max_stretch_m)));
    auto ch_to_j = [](const SaveFootLockChannel& ch) {
        JsonValue c = JsonValue::make_object();
        c.set("locked", ch.locked);
        c.set("prev_planted", ch.prev_planted);
        c.set("locked_world_pos", f3_to_json(ch.locked_world_pos));
        c.set("lock_weight", static_cast<double>(canonical_f32(ch.lock_weight)));
        c.set("last_skate_m", static_cast<double>(canonical_f32(ch.last_skate_m)));
        return c;
    };
    o.set("fl_left", ch_to_j(m.fl_left));
    o.set("fl_right", ch_to_j(m.fl_right));
    o.set("fl_max_skate_m", static_cast<double>(canonical_f32(m.fl_max_skate_m)));
    o.set("fl_engagements", m.fl_engagements);
    return o;
}

bool json_to_motion_matcher(const JsonValue* v, SaveMotionMatcherState& m) {
    if (!v || !v->is_object()) return false;
    auto j_to_ch = [](const JsonValue* c, SaveFootLockChannel& ch) {
        return c && c->is_object() &&
               json_to_bool(c->find("locked"), ch.locked) &&
               json_to_bool(c->find("prev_planted"), ch.prev_planted) &&
               json_to_f3(c->find("locked_world_pos"), ch.locked_world_pos) &&
               json_to_f32(c->find("lock_weight"), ch.lock_weight) &&
               json_to_f32(c->find("last_skate_m"), ch.last_skate_m);
    };
    return json_to_bool(v->find("enabled"), m.enabled) &&
           json_to_f32(v->find("blend_weight"), m.blend_weight) &&
           json_to_u32(v->find("current_clip_index"), m.current_clip_index) &&
           json_to_u32(v->find("current_db_frame_index"), m.current_db_frame_index) &&
           json_to_f32(v->find("current_time_sec"), m.current_time_sec) &&
           json_to_bool(v->find("current_looping"), m.current_looping) &&
           json_to_bool(v->find("current_left_planted"), m.current_left_planted) &&
           json_to_bool(v->find("current_right_planted"), m.current_right_planted) &&
           json_to_f32(v->find("time_since_last_search"), m.time_since_last_search) &&
           json_to_f32(v->find("search_interval_sec"), m.search_interval_sec) &&
           json_to_f32(v->find("continue_cost_bias"), m.continue_cost_bias) &&
           json_to_u32(v->find("required_tag_mask"), m.required_tag_mask) &&
           json_to_u32(v->find("allowed_tag_mask"), m.allowed_tag_mask) &&
           json_to_f3(v->find("desired_velocity_world"), m.desired_velocity_world) &&
           json_to_f3(v->find("desired_facing_world"), m.desired_facing_world) &&
           json_to_f32(v->find("weight_traj_pos"), m.weight_traj_pos) &&
           json_to_f32(v->find("weight_traj_dir"), m.weight_traj_dir) &&
           json_to_f32(v->find("weight_pose_pos"), m.weight_pose_pos) &&
           json_to_f32(v->find("weight_pose_vel"), m.weight_pose_vel) &&
           json_to_f32(v->find("weight_hip_vel"), m.weight_hip_vel) &&
           json_to_bool(v->find("use_inertialization"), m.use_inertialization) &&
           json_to_f32(v->find("inertialize_half_life_sec"), m.inertialize_half_life_sec) &&
           json_to_u32(v->find("total_searches"), m.total_searches) &&
           json_to_u32(v->find("total_cuts"), m.total_cuts) &&
           json_to_f32(v->find("last_search_cost"), m.last_search_cost) &&
           json_to_f32(v->find("last_pruned_ratio"), m.last_pruned_ratio) &&
           json_to_f2(v->find("pred_vel_xz"), m.pred_vel_xz) &&
           json_to_f2(v->find("pred_acc_xz"), m.pred_acc_xz) &&
           json_to_f32(v->find("pred_facing_yaw"), m.pred_facing_yaw) &&
           json_to_f32(v->find("pred_yaw_vel"), m.pred_yaw_vel) &&
           json_to_f32(v->find("pred_vel_half_life"), m.pred_vel_half_life) &&
           json_to_f32(v->find("pred_facing_half_life"), m.pred_facing_half_life) &&
           json_to_bool(v->find("foot_lock_enabled"), m.foot_lock_enabled) &&
           json_to_u32(v->find("fl_left_hip"), m.fl_left_hip) &&
           json_to_u32(v->find("fl_left_knee"), m.fl_left_knee) &&
           json_to_u32(v->find("fl_left_ankle"), m.fl_left_ankle) &&
           json_to_u32(v->find("fl_right_hip"), m.fl_right_hip) &&
           json_to_u32(v->find("fl_right_knee"), m.fl_right_knee) &&
           json_to_u32(v->find("fl_right_ankle"), m.fl_right_ankle) &&
           json_to_f3(v->find("fl_left_pole"), m.fl_left_pole) &&
           json_to_f3(v->find("fl_right_pole"), m.fl_right_pole) &&
           json_to_f32(v->find("fl_unlock_blend_sec"), m.fl_unlock_blend_sec) &&
           json_to_f32(v->find("fl_max_stretch_m"), m.fl_max_stretch_m) &&
           j_to_ch(v->find("fl_left"), m.fl_left) &&
           j_to_ch(v->find("fl_right"), m.fl_right) &&
           json_to_f32(v->find("fl_max_skate_m"), m.fl_max_skate_m) &&
           json_to_u32(v->find("fl_engagements"), m.fl_engagements);
}

JsonValue inertializer_to_json(const SaveInertializerState& in) {
    JsonValue o = JsonValue::make_object();
    o.set("enabled", in.enabled);
    o.set("mode", static_cast<uint32_t>(in.mode));
    o.set("half_life_sec", static_cast<double>(canonical_f32(in.half_life_sec)));
    o.set("duration_sec", static_cast<double>(canonical_f32(in.duration_sec)));
    o.set("elapsed_sec", static_cast<double>(canonical_f32(in.elapsed_sec)));
    o.set("active", in.active);
    o.set("has_prev_pose", in.has_prev_pose);
    o.set("prev_dt", static_cast<double>(canonical_f32(in.prev_dt)));
    o.set("cut_count", in.cut_count);
    JsonValue jo = JsonValue::make_array();
    for (const auto& j : in.offsets) {
        JsonValue e = JsonValue::make_object();
        e.set("pos", f3_to_json(j.pos)); e.set("pos_vel", f3_to_json(j.pos_vel));
        e.set("rot_vec", f3_to_json(j.rot_vec)); e.set("rot_vel", f3_to_json(j.rot_vel));
        e.set("scale", f3_to_json(j.scale)); e.set("scale_vel", f3_to_json(j.scale_vel));
        e.set("pos_x0", f3_to_json(j.pos_x0)); e.set("pos_v0", f3_to_json(j.pos_v0));
        e.set("rot_x0", f3_to_json(j.rot_x0)); e.set("rot_v0", f3_to_json(j.rot_v0));
        e.set("scale_x0", f3_to_json(j.scale_x0)); e.set("scale_v0", f3_to_json(j.scale_v0));
        jo.push_back(std::move(e));
    }
    o.set("offsets", std::move(jo));
    JsonValue jp = JsonValue::make_array();
    for (const auto& p : in.prev_output_pose) {
        JsonValue e = JsonValue::make_object();
        e.set("position", f3_to_json(p.position));
        e.set("rotation", quat_to_json(p.rotation));
        e.set("scale", f3_to_json(p.scale));
        jp.push_back(std::move(e));
    }
    o.set("prev_output_pose", std::move(jp));
    JsonValue jv = JsonValue::make_array();
    for (const auto& vel : in.prev_output_vel) {
        JsonValue e = JsonValue::make_object();
        e.set("linear_vel", f3_to_json(vel.linear_vel));
        e.set("angular_vel", f3_to_json(vel.angular_vel));
        e.set("scale_vel", f3_to_json(vel.scale_vel));
        jv.push_back(std::move(e));
    }
    o.set("prev_output_vel", std::move(jv));
    return o;
}

bool json_to_inertializer(const JsonValue* v, SaveInertializerState& in) {
    if (!v || !v->is_object()) return false;
    uint32_t m = 0u;
    if (!json_to_bool(v->find("enabled"), in.enabled) ||
        !json_to_u32(v->find("mode"), m) || m > 1u ||
        !json_to_f32(v->find("half_life_sec"), in.half_life_sec) ||
        !json_to_f32(v->find("duration_sec"), in.duration_sec) ||
        !json_to_f32(v->find("elapsed_sec"), in.elapsed_sec) ||
        !json_to_bool(v->find("active"), in.active) ||
        !json_to_bool(v->find("has_prev_pose"), in.has_prev_pose) ||
        !json_to_f32(v->find("prev_dt"), in.prev_dt) ||
        !json_to_u32(v->find("cut_count"), in.cut_count)) {
        return false;
    }
    in.mode = static_cast<uint8_t>(m);
    if (const JsonValue* jo = v->find("offsets")) {
        if (!jo->is_array() || jo->array_val.size() > kMaxSaveAdvAnimJoints) return false;
        in.offsets.resize(jo->array_val.size());
        for (size_t i = 0u; i < jo->array_val.size(); ++i) {
            const JsonValue& e = jo->array_val[i];
            auto& d = in.offsets[i];
            if (!e.is_object() ||
                !json_to_f3(e.find("pos"), d.pos) || !json_to_f3(e.find("pos_vel"), d.pos_vel) ||
                !json_to_f3(e.find("rot_vec"), d.rot_vec) || !json_to_f3(e.find("rot_vel"), d.rot_vel) ||
                !json_to_f3(e.find("scale"), d.scale) || !json_to_f3(e.find("scale_vel"), d.scale_vel) ||
                !json_to_f3(e.find("pos_x0"), d.pos_x0) || !json_to_f3(e.find("pos_v0"), d.pos_v0) ||
                !json_to_f3(e.find("rot_x0"), d.rot_x0) || !json_to_f3(e.find("rot_v0"), d.rot_v0) ||
                !json_to_f3(e.find("scale_x0"), d.scale_x0) || !json_to_f3(e.find("scale_v0"), d.scale_v0)) {
                return false;
            }
        }
    }
    if (const JsonValue* jp = v->find("prev_output_pose")) {
        if (!jp->is_array() || jp->array_val.size() > kMaxSaveAdvAnimJoints) return false;
        in.prev_output_pose.resize(jp->array_val.size());
        for (size_t i = 0u; i < jp->array_val.size(); ++i) {
            const JsonValue& e = jp->array_val[i];
            if (!e.is_object() ||
                !json_to_f3(e.find("position"), in.prev_output_pose[i].position) ||
                !json_to_quat(e.find("rotation"), in.prev_output_pose[i].rotation) ||
                !json_to_f3(e.find("scale"), in.prev_output_pose[i].scale)) {
                return false;
            }
        }
    }
    if (const JsonValue* jv = v->find("prev_output_vel")) {
        if (!jv->is_array() || jv->array_val.size() > kMaxSaveAdvAnimJoints) return false;
        in.prev_output_vel.resize(jv->array_val.size());
        for (size_t i = 0u; i < jv->array_val.size(); ++i) {
            const JsonValue& e = jv->array_val[i];
            if (!e.is_object() ||
                !json_to_f3(e.find("linear_vel"), in.prev_output_vel[i].linear_vel) ||
                !json_to_f3(e.find("angular_vel"), in.prev_output_vel[i].angular_vel) ||
                !json_to_f3(e.find("scale_vel"), in.prev_output_vel[i].scale_vel)) {
                return false;
            }
        }
    }
    return true;
}

JsonValue foot_placement_to_json(const SaveFootPlacementState& fp) {
    JsonValue o = JsonValue::make_object();
    o.set("enabled", fp.enabled);
    o.set("pelvis_joint", fp.pelvis_joint);
    o.set("left_hip_joint", fp.left_hip_joint); o.set("left_knee_joint", fp.left_knee_joint); o.set("left_ankle_joint", fp.left_ankle_joint);
    o.set("right_hip_joint", fp.right_hip_joint); o.set("right_knee_joint", fp.right_knee_joint); o.set("right_ankle_joint", fp.right_ankle_joint);
    o.set("left_knee_pole_local", f3_to_json(fp.left_knee_pole_local));
    o.set("right_knee_pole_local", f3_to_json(fp.right_knee_pole_local));
    o.set("foot_height_offset", static_cast<double>(canonical_f32(fp.foot_height_offset)));
    o.set("ray_start_height", static_cast<double>(canonical_f32(fp.ray_start_height)));
    o.set("ray_length", static_cast<double>(canonical_f32(fp.ray_length)));
    o.set("max_step_up", static_cast<double>(canonical_f32(fp.max_step_up)));
    o.set("max_step_down", static_cast<double>(canonical_f32(fp.max_step_down)));
    o.set("pelvis_half_life_sec", static_cast<double>(canonical_f32(fp.pelvis_half_life_sec)));
    o.set("foot_offset_half_life_sec", static_cast<double>(canonical_f32(fp.foot_offset_half_life_sec)));
    o.set("ankle_align_half_life_sec", static_cast<double>(canonical_f32(fp.ankle_align_half_life_sec)));
    o.set("max_ankle_pitch_deg", static_cast<double>(canonical_f32(fp.max_ankle_pitch_deg)));
    o.set("max_ankle_roll_deg", static_cast<double>(canonical_f32(fp.max_ankle_roll_deg)));
    o.set("weight", static_cast<double>(canonical_f32(fp.weight)));
    o.set("pelvis_offset_y", static_cast<double>(canonical_f32(fp.pelvis_offset_y)));
    o.set("pelvis_offset_vel_y", static_cast<double>(canonical_f32(fp.pelvis_offset_vel_y)));
    o.set("left_foot_offset_y", static_cast<double>(canonical_f32(fp.left_foot_offset_y)));
    o.set("left_foot_vel_y", static_cast<double>(canonical_f32(fp.left_foot_vel_y)));
    o.set("right_foot_offset_y", static_cast<double>(canonical_f32(fp.right_foot_offset_y)));
    o.set("right_foot_vel_y", static_cast<double>(canonical_f32(fp.right_foot_vel_y)));
    o.set("left_ground_normal", f3_to_json(fp.left_ground_normal));
    o.set("right_ground_normal", f3_to_json(fp.right_ground_normal));
    o.set("left_ankle_pitch_rad", static_cast<double>(canonical_f32(fp.left_ankle_pitch_rad)));
    o.set("left_ankle_pitch_vel", static_cast<double>(canonical_f32(fp.left_ankle_pitch_vel)));
    o.set("left_ankle_roll_rad", static_cast<double>(canonical_f32(fp.left_ankle_roll_rad)));
    o.set("left_ankle_roll_vel", static_cast<double>(canonical_f32(fp.left_ankle_roll_vel)));
    o.set("right_ankle_pitch_rad", static_cast<double>(canonical_f32(fp.right_ankle_pitch_rad)));
    o.set("right_ankle_pitch_vel", static_cast<double>(canonical_f32(fp.right_ankle_pitch_vel)));
    o.set("right_ankle_roll_rad", static_cast<double>(canonical_f32(fp.right_ankle_roll_rad)));
    o.set("right_ankle_roll_vel", static_cast<double>(canonical_f32(fp.right_ankle_roll_vel)));
    o.set("left_grounded", fp.left_grounded);
    o.set("right_grounded", fp.right_grounded);
    return o;
}

bool json_to_foot_placement(const JsonValue* v, SaveFootPlacementState& fp) {
    if (!v || !v->is_object()) return false;
    return json_to_bool(v->find("enabled"), fp.enabled) &&
           json_to_u32(v->find("pelvis_joint"), fp.pelvis_joint) &&
           json_to_u32(v->find("left_hip_joint"), fp.left_hip_joint) &&
           json_to_u32(v->find("left_knee_joint"), fp.left_knee_joint) &&
           json_to_u32(v->find("left_ankle_joint"), fp.left_ankle_joint) &&
           json_to_u32(v->find("right_hip_joint"), fp.right_hip_joint) &&
           json_to_u32(v->find("right_knee_joint"), fp.right_knee_joint) &&
           json_to_u32(v->find("right_ankle_joint"), fp.right_ankle_joint) &&
           json_to_f3(v->find("left_knee_pole_local"), fp.left_knee_pole_local) &&
           json_to_f3(v->find("right_knee_pole_local"), fp.right_knee_pole_local) &&
           json_to_f32(v->find("foot_height_offset"), fp.foot_height_offset) &&
           json_to_f32(v->find("ray_start_height"), fp.ray_start_height) &&
           json_to_f32(v->find("ray_length"), fp.ray_length) &&
           json_to_f32(v->find("max_step_up"), fp.max_step_up) &&
           json_to_f32(v->find("max_step_down"), fp.max_step_down) &&
           json_to_f32(v->find("pelvis_half_life_sec"), fp.pelvis_half_life_sec) &&
           json_to_f32(v->find("foot_offset_half_life_sec"), fp.foot_offset_half_life_sec) &&
           json_to_f32(v->find("ankle_align_half_life_sec"), fp.ankle_align_half_life_sec) &&
           json_to_f32(v->find("max_ankle_pitch_deg"), fp.max_ankle_pitch_deg) &&
           json_to_f32(v->find("max_ankle_roll_deg"), fp.max_ankle_roll_deg) &&
           json_to_f32(v->find("weight"), fp.weight) &&
           json_to_f32(v->find("pelvis_offset_y"), fp.pelvis_offset_y) &&
           json_to_f32(v->find("pelvis_offset_vel_y"), fp.pelvis_offset_vel_y) &&
           json_to_f32(v->find("left_foot_offset_y"), fp.left_foot_offset_y) &&
           json_to_f32(v->find("left_foot_vel_y"), fp.left_foot_vel_y) &&
           json_to_f32(v->find("right_foot_offset_y"), fp.right_foot_offset_y) &&
           json_to_f32(v->find("right_foot_vel_y"), fp.right_foot_vel_y) &&
           json_to_f3(v->find("left_ground_normal"), fp.left_ground_normal) &&
           json_to_f3(v->find("right_ground_normal"), fp.right_ground_normal) &&
           json_to_f32(v->find("left_ankle_pitch_rad"), fp.left_ankle_pitch_rad) &&
           json_to_f32(v->find("left_ankle_pitch_vel"), fp.left_ankle_pitch_vel) &&
           json_to_f32(v->find("left_ankle_roll_rad"), fp.left_ankle_roll_rad) &&
           json_to_f32(v->find("left_ankle_roll_vel"), fp.left_ankle_roll_vel) &&
           json_to_f32(v->find("right_ankle_pitch_rad"), fp.right_ankle_pitch_rad) &&
           json_to_f32(v->find("right_ankle_pitch_vel"), fp.right_ankle_pitch_vel) &&
           json_to_f32(v->find("right_ankle_roll_rad"), fp.right_ankle_roll_rad) &&
           json_to_f32(v->find("right_ankle_roll_vel"), fp.right_ankle_roll_vel) &&
           json_to_bool(v->find("left_grounded"), fp.left_grounded) &&
           json_to_bool(v->find("right_grounded"), fp.right_grounded);
}

JsonValue aim_ik_to_json(const SaveAimIkEntry& a) {
    JsonValue o = JsonValue::make_object();
    o.set("enabled", a.enabled);
    JsonValue jc = JsonValue::make_array();
    for (uint32_t j : a.chain_joints) jc.push_back(j);
    o.set("chain_joints", std::move(jc));
    JsonValue jw = JsonValue::make_array();
    for (float w : a.bone_weights) jw.push_back(static_cast<double>(canonical_f32(w)));
    o.set("bone_weights", std::move(jw));
    o.set("local_aim_axis", f3_to_json(a.local_aim_axis));
    o.set("local_up_axis", f3_to_json(a.local_up_axis));
    o.set("target_world_pos", f3_to_json(a.target_world_pos));
    o.set("max_yaw_deg", static_cast<double>(canonical_f32(a.max_yaw_deg)));
    o.set("max_pitch_deg", static_cast<double>(canonical_f32(a.max_pitch_deg)));
    o.set("deadzone_deg", static_cast<double>(canonical_f32(a.deadzone_deg)));
    o.set("behind_fade_start_deg", static_cast<double>(canonical_f32(a.behind_fade_start_deg)));
    o.set("behind_fade_end_deg", static_cast<double>(canonical_f32(a.behind_fade_end_deg)));
    o.set("half_life_sec", static_cast<double>(canonical_f32(a.half_life_sec)));
    o.set("weight", static_cast<double>(canonical_f32(a.weight)));
    o.set("current_yaw_rad", static_cast<double>(canonical_f32(a.current_yaw_rad)));
    o.set("yaw_vel_rad", static_cast<double>(canonical_f32(a.yaw_vel_rad)));
    o.set("current_pitch_rad", static_cast<double>(canonical_f32(a.current_pitch_rad)));
    o.set("pitch_vel_rad", static_cast<double>(canonical_f32(a.pitch_vel_rad)));
    o.set("effective_weight", static_cast<double>(canonical_f32(a.effective_weight)));
    return o;
}

bool json_to_aim_ik(const JsonValue* v, SaveAimIkEntry& a) {
    if (!v || !v->is_object()) return false;
    const JsonValue* jc = v->find("chain_joints");
    const JsonValue* jw = v->find("bone_weights");
    if (!jc || !jc->is_array() || jc->array_val.size() > kMaxSaveAdvAnimJoints ||
        !jw || !jw->is_array() || jw->array_val.size() > kMaxSaveAdvAnimJoints) {
        return false;
    }
    a.chain_joints.resize(jc->array_val.size());
    for (size_t i = 0u; i < jc->array_val.size(); ++i) {
        if (!json_to_u32(&jc->array_val[i], a.chain_joints[i])) return false;
    }
    a.bone_weights.resize(jw->array_val.size());
    for (size_t i = 0u; i < jw->array_val.size(); ++i) {
        if (!json_to_f32(&jw->array_val[i], a.bone_weights[i])) return false;
    }
    return json_to_bool(v->find("enabled"), a.enabled) &&
           json_to_f3(v->find("local_aim_axis"), a.local_aim_axis) &&
           json_to_f3(v->find("local_up_axis"), a.local_up_axis) &&
           json_to_f3(v->find("target_world_pos"), a.target_world_pos) &&
           json_to_f32(v->find("max_yaw_deg"), a.max_yaw_deg) &&
           json_to_f32(v->find("max_pitch_deg"), a.max_pitch_deg) &&
           json_to_f32(v->find("deadzone_deg"), a.deadzone_deg) &&
           json_to_f32(v->find("behind_fade_start_deg"), a.behind_fade_start_deg) &&
           json_to_f32(v->find("behind_fade_end_deg"), a.behind_fade_end_deg) &&
           json_to_f32(v->find("half_life_sec"), a.half_life_sec) &&
           json_to_f32(v->find("weight"), a.weight) &&
           json_to_f32(v->find("current_yaw_rad"), a.current_yaw_rad) &&
           json_to_f32(v->find("yaw_vel_rad"), a.yaw_vel_rad) &&
           json_to_f32(v->find("current_pitch_rad"), a.current_pitch_rad) &&
           json_to_f32(v->find("pitch_vel_rad"), a.pitch_vel_rad) &&
           json_to_f32(v->find("effective_weight"), a.effective_weight);
}

JsonValue hand_ik_to_json(const SaveHandIkEntry& h) {
    JsonValue o = JsonValue::make_object();
    o.set("enabled", h.enabled);
    o.set("shoulder_joint", h.shoulder_joint);
    o.set("elbow_joint", h.elbow_joint);
    o.set("wrist_joint", h.wrist_joint);
    o.set("clavicle_joint", h.clavicle_joint);
    o.set("target_world_pos", f3_to_json(h.target_world_pos));
    o.set("target_world_rot", quat_to_json(h.target_world_rot));
    o.set("align_wrist_rotation", h.align_wrist_rotation);
    o.set("elbow_pole_local", f3_to_json(h.elbow_pole_local));
    o.set("target_entity_id", h.target_entity_id.is_valid() ? h.target_entity_id.to_string() : std::string{});
    o.set("target_socket_local_pos", f3_to_json(h.target_socket_local_pos));
    o.set("target_socket_local_rot", quat_to_json(h.target_socket_local_rot));
    o.set("max_reach_ratio", static_cast<double>(canonical_f32(h.max_reach_ratio)));
    o.set("engage_blend_sec", static_cast<double>(canonical_f32(h.engage_blend_sec)));
    o.set("release_blend_sec", static_cast<double>(canonical_f32(h.release_blend_sec)));
    o.set("engage", h.engage);
    o.set("weight", static_cast<double>(canonical_f32(h.weight)));
    o.set("blend_alpha", static_cast<double>(canonical_f32(h.blend_alpha)));
    o.set("last_resolved_world_pos", f3_to_json(h.last_resolved_world_pos));
    o.set("last_resolved_world_rot", quat_to_json(h.last_resolved_world_rot));
    o.set("last_final_error", static_cast<double>(canonical_f32(h.last_final_error)));
    o.set("clamped", h.clamped);
    return o;
}

bool json_to_hand_ik(const JsonValue* v, SaveHandIkEntry& h) {
    if (!v || !v->is_object()) return false;
    return json_to_bool(v->find("enabled"), h.enabled) &&
           json_to_u32(v->find("shoulder_joint"), h.shoulder_joint) &&
           json_to_u32(v->find("elbow_joint"), h.elbow_joint) &&
           json_to_u32(v->find("wrist_joint"), h.wrist_joint) &&
           json_to_u32(v->find("clavicle_joint"), h.clavicle_joint) &&
           json_to_f3(v->find("target_world_pos"), h.target_world_pos) &&
           json_to_quat(v->find("target_world_rot"), h.target_world_rot) &&
           json_to_bool(v->find("align_wrist_rotation"), h.align_wrist_rotation) &&
           json_to_f3(v->find("elbow_pole_local"), h.elbow_pole_local) &&
           json_to_entity_id(v->find("target_entity_id"), h.target_entity_id, true) &&
           json_to_f3(v->find("target_socket_local_pos"), h.target_socket_local_pos) &&
           json_to_quat(v->find("target_socket_local_rot"), h.target_socket_local_rot) &&
           json_to_f32(v->find("max_reach_ratio"), h.max_reach_ratio) &&
           json_to_f32(v->find("engage_blend_sec"), h.engage_blend_sec) &&
           json_to_f32(v->find("release_blend_sec"), h.release_blend_sec) &&
           json_to_bool(v->find("engage"), h.engage) &&
           json_to_f32(v->find("weight"), h.weight) &&
           json_to_f32(v->find("blend_alpha"), h.blend_alpha) &&
           json_to_f3(v->find("last_resolved_world_pos"), h.last_resolved_world_pos) &&
           json_to_quat(v->find("last_resolved_world_rot"), h.last_resolved_world_rot) &&
           json_to_f32(v->find("last_final_error"), h.last_final_error) &&
           json_to_bool(v->find("clamped"), h.clamped);
}

JsonValue control_rig_state_to_json(const SaveControlRigState& cr) {
    JsonValue o = JsonValue::make_object();
    o.set("graph_hash", std::to_string(cr.graph_hash));
    o.set("enabled", cr.enabled);
    JsonValue sarr = JsonValue::make_array();
    for (const auto& s : cr.springs) {
        JsonValue jo = JsonValue::make_object();
        jo.set("node_id", s.node_id);
        jo.set("initialized", s.initialized);
        jo.set("tip_pos", f3_to_json(s.tip_pos));
        jo.set("tip_vel", f3_to_json(s.tip_vel));
        jo.set("last_anchor_pos", f3_to_json(s.last_anchor_pos));
        jo.set("accum_ticks", std::to_string(s.accum_ticks));
        jo.set("step_count", std::to_string(s.step_count));
        sarr.push_back(std::move(jo));
    }
    o.set("springs", std::move(sarr));
    JsonValue aarr = JsonValue::make_array();
    for (const auto& a : cr.aims) {
        JsonValue jo = JsonValue::make_object();
        jo.set("node_id", a.node_id);
        jo.set("initialized", a.initialized);
        jo.set("current_yaw_rad", a.current_yaw_rad);
        jo.set("current_pitch_rad", a.current_pitch_rad);
        aarr.push_back(std::move(jo));
    }
    o.set("aims", std::move(aarr));
    JsonValue oarr = JsonValue::make_array();
    for (const auto& ov : cr.overrides) {
        JsonValue jo = JsonValue::make_object();
        jo.set("node_id", ov.node_id);
        if (ov.has_target_pos) jo.set("target_pos", f3_to_json(ov.target_pos));
        if (ov.has_pole_vector) jo.set("pole_vector", f3_to_json(ov.pole_vector));
        if (ov.has_weight) jo.set("weight", ov.weight);
        if (ov.has_floor_height) jo.set("floor_height", ov.floor_height);
        oarr.push_back(std::move(jo));
    }
    o.set("overrides", std::move(oarr));
    return o;
}

bool json_to_control_rig_state(const JsonValue* v, SaveControlRigState& cr) {
    if (!v || !v->is_object()) return false;
    auto parse_u64_field = [](const JsonValue* jv, uint64_t& out) noexcept -> bool {
        if (!jv) return false;
        if (jv->is_string()) {
            uint64_t parsed = 0ULL;
            auto [ptr, ec] = std::from_chars(jv->string_val.data(), jv->string_val.data() + jv->string_val.size(), parsed);
            if (ec != std::errc{} || ptr != jv->string_val.data() + jv->string_val.size()) return false;
            out = parsed;
            return true;
        }
        return json_to_u64(jv, out);
    };
    if (!parse_u64_field(v->find("graph_hash"), cr.graph_hash) ||
        !json_to_bool(v->find("enabled"), cr.enabled)) {
        return false;
    }
    if (const JsonValue* js = v->find("springs")) {
        if (!js->is_array() || js->array_val.size() > kMaxSaveControlRigNodes) return false;
        cr.springs.resize(js->array_val.size());
        for (size_t i = 0u; i < js->array_val.size(); ++i) {
            const JsonValue& e = js->array_val[i];
            if (!e.is_object()) return false;
            auto& s = cr.springs[i];
            if (!json_to_u32(e.find("node_id"), s.node_id) ||
                !json_to_bool(e.find("initialized"), s.initialized) ||
                !json_to_f3(e.find("tip_pos"), s.tip_pos) ||
                !json_to_f3(e.find("tip_vel"), s.tip_vel) ||
                !json_to_f3(e.find("last_anchor_pos"), s.last_anchor_pos) ||
                !parse_u64_field(e.find("accum_ticks"), s.accum_ticks) ||
                !parse_u64_field(e.find("step_count"), s.step_count)) {
                return false;
            }
        }
    }
    if (const JsonValue* ja = v->find("aims")) {
        if (!ja->is_array() || ja->array_val.size() > kMaxSaveControlRigNodes) return false;
        cr.aims.resize(ja->array_val.size());
        for (size_t i = 0u; i < ja->array_val.size(); ++i) {
            const JsonValue& e = ja->array_val[i];
            if (!e.is_object()) return false;
            auto& a = cr.aims[i];
            if (!json_to_u32(e.find("node_id"), a.node_id) ||
                !json_to_bool(e.find("initialized"), a.initialized) ||
                !json_to_f32(e.find("current_yaw_rad"), a.current_yaw_rad) ||
                !json_to_f32(e.find("current_pitch_rad"), a.current_pitch_rad)) {
                return false;
            }
        }
    }
    if (const JsonValue* jo = v->find("overrides")) {
        if (!jo->is_array() || jo->array_val.size() > kMaxSaveControlRigNodes) return false;
        cr.overrides.resize(jo->array_val.size());
        for (size_t i = 0u; i < jo->array_val.size(); ++i) {
            const JsonValue& e = jo->array_val[i];
            if (!e.is_object()) return false;
            auto& ov = cr.overrides[i];
            if (!json_to_u32(e.find("node_id"), ov.node_id)) return false;
            if (const JsonValue* jt = e.find("target_pos")) {
                if (!json_to_f3(jt, ov.target_pos)) return false;
                ov.has_target_pos = true;
            }
            if (const JsonValue* jp = e.find("pole_vector")) {
                if (!json_to_f3(jp, ov.pole_vector)) return false;
                ov.has_pole_vector = true;
            }
            if (const JsonValue* jw = e.find("weight")) {
                if (!json_to_f32(jw, ov.weight)) return false;
                ov.has_weight = true;
            }
            if (const JsonValue* jf = e.find("floor_height")) {
                if (!json_to_f32(jf, ov.floor_height)) return false;
                ov.has_floor_height = true;
            }
        }
    }
    return true;
}

JsonValue motion_warper_state_to_json(const SaveMotionWarpState& mw) {
    JsonValue o = JsonValue::make_object();
    o.set("track_hash", std::to_string(mw.track_hash));
    o.set("enabled", mw.enabled);
    o.set("active", mw.active);
    o.set("auto_warp_root_motion", mw.auto_warp_root_motion);
    o.set("active_window_index", mw.active_window_index);
    o.set("current_time_sec", static_cast<double>(canonical_f32(mw.current_time_sec)));
    o.set("prev_time_sec", static_cast<double>(canonical_f32(mw.prev_time_sec)));
    o.set("ticks_in_window", mw.ticks_in_window);
    o.set("completed_warps", mw.completed_warps);
    o.set("obstructed_warps", mw.obstructed_warps);
    o.set("last_status", static_cast<uint32_t>(mw.last_status));
    o.set("last_collision_status", static_cast<uint32_t>(mw.last_collision_status));
    o.set("window_start_pos", f3_to_json(mw.window_start_pos));
    o.set("window_start_rot", quat_to_json(mw.window_start_rot));
    o.set("last_resolved_target_pos", f3_to_json(mw.last_resolved_target_pos));
    o.set("last_resolved_target_rot", quat_to_json(mw.last_resolved_target_rot));
    o.set("last_warped_delta_pos", f3_to_json(mw.last_warped_delta_pos));
    o.set("last_warped_delta_rot", quat_to_json(mw.last_warped_delta_rot));
    o.set("accumulated_warp_offset", f3_to_json(mw.accumulated_warp_offset));
    o.set("has_last_hand_ik", mw.has_last_hand_ik);
    o.set("last_hand_ik_world_pos", f3_to_json(mw.last_hand_ik_world_pos));
    JsonValue tarr = JsonValue::make_array();
    for (const SaveMotionWarpTarget& t : mw.targets) {
        JsonValue jo = JsonValue::make_object();
        jo.set("name", t.name);
        jo.set("position", f3_to_json(t.position));
        jo.set("rotation", quat_to_json(t.rotation));
        jo.set("follow_entity_id", t.follow_entity_id.is_valid() ? t.follow_entity_id.to_string() : std::string{});
        jo.set("local_offset", f3_to_json(t.local_offset));
        jo.set("local_rot_offset", quat_to_json(t.local_rot_offset));
        jo.set("offset_in_target_space", t.offset_in_target_space);
        jo.set("use_approach_offset", t.use_approach_offset);
        jo.set("approach_distance", static_cast<double>(canonical_f32(t.approach_distance)));
        jo.set("has_facing_pos", t.has_facing_pos);
        jo.set("facing_pos", f3_to_json(t.facing_pos));
        jo.set("has_hand_ik_anchor", t.has_hand_ik_anchor);
        jo.set("hand_ik_world_pos", f3_to_json(t.hand_ik_world_pos));
        jo.set("active", t.active);
        tarr.push_back(std::move(jo));
    }
    o.set("targets", std::move(tarr));
    return o;
}

bool json_to_motion_warper_state(const JsonValue* v, SaveMotionWarpState& mw) {
    if (!v || !v->is_object()) return false;
    auto parse_u64_field = [](const JsonValue* jv, uint64_t& out) noexcept -> bool {
        if (!jv) return false;
        if (jv->is_string()) {
            uint64_t parsed = 0ULL;
            auto [ptr, ec] = std::from_chars(jv->string_val.data(), jv->string_val.data() + jv->string_val.size(), parsed);
            if (ec != std::errc{} || ptr != jv->string_val.data() + jv->string_val.size()) return false;
            out = parsed;
            return true;
        }
        return json_to_u64(jv, out);
    };
    uint32_t last_st = 0u;
    uint32_t last_col = 0u;
    if (!parse_u64_field(v->find("track_hash"), mw.track_hash) ||
        !json_to_bool(v->find("enabled"), mw.enabled) ||
        !json_to_bool(v->find("active"), mw.active) ||
        !json_to_bool(v->find("auto_warp_root_motion"), mw.auto_warp_root_motion) ||
        !json_to_u32(v->find("active_window_index"), mw.active_window_index) ||
        !json_to_f32(v->find("current_time_sec"), mw.current_time_sec) ||
        !json_to_f32(v->find("prev_time_sec"), mw.prev_time_sec) ||
        !json_to_u32(v->find("ticks_in_window"), mw.ticks_in_window) ||
        !json_to_u32(v->find("completed_warps"), mw.completed_warps) ||
        !json_to_u32(v->find("obstructed_warps"), mw.obstructed_warps) ||
        !json_to_u32(v->find("last_status"), last_st) || last_st > 4u ||
        !json_to_u32(v->find("last_collision_status"), last_col) || last_col > 4u ||
        !json_to_f3(v->find("window_start_pos"), mw.window_start_pos) ||
        !json_to_quat(v->find("window_start_rot"), mw.window_start_rot) ||
        !json_to_f3(v->find("last_resolved_target_pos"), mw.last_resolved_target_pos) ||
        !json_to_quat(v->find("last_resolved_target_rot"), mw.last_resolved_target_rot) ||
        !json_to_f3(v->find("last_warped_delta_pos"), mw.last_warped_delta_pos) ||
        !json_to_quat(v->find("last_warped_delta_rot"), mw.last_warped_delta_rot) ||
        !json_to_f3(v->find("accumulated_warp_offset"), mw.accumulated_warp_offset) ||
        !json_to_bool(v->find("has_last_hand_ik"), mw.has_last_hand_ik) ||
        !json_to_f3(v->find("last_hand_ik_world_pos"), mw.last_hand_ik_world_pos)) {
        return false;
    }
    mw.last_status = static_cast<uint8_t>(last_st);
    mw.last_collision_status = static_cast<uint8_t>(last_col);

    if (const JsonValue* jt = v->find("targets")) {
        if (!jt->is_array() || jt->array_val.size() > kMaxSaveMotionWarpTargets) return false;
        mw.targets.resize(jt->array_val.size());
        for (size_t i = 0u; i < jt->array_val.size(); ++i) {
            const JsonValue& e = jt->array_val[i];
            if (!e.is_object()) return false;
            SaveMotionWarpTarget& t = mw.targets[i];
            const JsonValue* jnm = e.find("name");
            if (!jnm || !jnm->is_string() || jnm->string_val.empty() ||
                jnm->string_val.size() > kMaxSaveMotionWarpNameBytes) {
                return false;
            }
            t.name = jnm->string_val;
            if (!json_to_f3(e.find("position"), t.position) ||
                !json_to_quat(e.find("rotation"), t.rotation) ||
                !json_to_entity_id(e.find("follow_entity_id"), t.follow_entity_id, true) ||
                !json_to_f3(e.find("local_offset"), t.local_offset) ||
                !json_to_quat(e.find("local_rot_offset"), t.local_rot_offset) ||
                !json_to_bool(e.find("offset_in_target_space"), t.offset_in_target_space) ||
                !json_to_bool(e.find("use_approach_offset"), t.use_approach_offset) ||
                !json_to_f32(e.find("approach_distance"), t.approach_distance) ||
                !json_to_bool(e.find("has_facing_pos"), t.has_facing_pos) ||
                !json_to_f3(e.find("facing_pos"), t.facing_pos) ||
                !json_to_bool(e.find("has_hand_ik_anchor"), t.has_hand_ik_anchor) ||
                !json_to_f3(e.find("hand_ik_world_pos"), t.hand_ik_world_pos) ||
                !json_to_bool(e.find("active"), t.active)) {
                return false;
            }
        }
    }
    return true;
}

JsonValue adv_anim_to_json(const SaveAdvancedAnimState& adv) {
    JsonValue o = JsonValue::make_object();
    if (adv.motion_matcher) o.set("motion_matcher", motion_matcher_to_json(*adv.motion_matcher));
    if (adv.inertializer) o.set("inertializer", inertializer_to_json(*adv.inertializer));
    if (adv.foot_placement) o.set("foot_placement", foot_placement_to_json(*adv.foot_placement));
    if (!adv.aim_iks.empty()) {
        JsonValue arr = JsonValue::make_array();
        for (const auto& a : adv.aim_iks) arr.push_back(aim_ik_to_json(a));
        o.set("aim_iks", std::move(arr));
    }
    if (!adv.hand_iks.empty()) {
        JsonValue arr = JsonValue::make_array();
        for (const auto& h : adv.hand_iks) arr.push_back(hand_ik_to_json(h));
        o.set("hand_iks", std::move(arr));
    }
    if (adv.graph_motion_matcher) o.set("graph_motion_matcher", motion_matcher_to_json(*adv.graph_motion_matcher));
    if (adv.graph_inertializer) o.set("graph_inertializer", inertializer_to_json(*adv.graph_inertializer));
    if (adv.graph_foot_placement) o.set("graph_foot_placement", foot_placement_to_json(*adv.graph_foot_placement));
    if (!adv.graph_aim_iks.empty()) {
        JsonValue arr = JsonValue::make_array();
        for (const auto& a : adv.graph_aim_iks) arr.push_back(aim_ik_to_json(a));
        o.set("graph_aim_iks", std::move(arr));
    }
    if (!adv.graph_hand_iks.empty()) {
        JsonValue arr = JsonValue::make_array();
        for (const auto& h : adv.graph_hand_iks) arr.push_back(hand_ik_to_json(h));
        o.set("graph_hand_iks", std::move(arr));
    }
    if (adv.control_rig) {
        o.set("control_rig", control_rig_state_to_json(*adv.control_rig));
    }
    if (adv.motion_warper) {
        o.set("motion_warper", motion_warper_state_to_json(*adv.motion_warper));
    }
    return o;
}

bool json_to_adv_anim(const JsonValue* v, SaveAdvancedAnimState& adv) {
    if (!v || !v->is_object()) return false;
    if (const JsonValue* j = v->find("motion_matcher")) {
        SaveMotionMatcherState m{};
        if (!json_to_motion_matcher(j, m)) return false;
        adv.motion_matcher = m;
    }
    if (const JsonValue* j = v->find("inertializer")) {
        SaveInertializerState in{};
        if (!json_to_inertializer(j, in)) return false;
        adv.inertializer = std::move(in);
    }
    if (const JsonValue* j = v->find("foot_placement")) {
        SaveFootPlacementState fp{};
        if (!json_to_foot_placement(j, fp)) return false;
        adv.foot_placement = fp;
    }
    if (const JsonValue* j = v->find("aim_iks")) {
        if (!j->is_array() || j->array_val.size() > kMaxSaveAnimIks) return false;
        adv.aim_iks.resize(j->array_val.size());
        for (size_t i = 0u; i < j->array_val.size(); ++i) {
            if (!json_to_aim_ik(&j->array_val[i], adv.aim_iks[i])) return false;
        }
    }
    if (const JsonValue* j = v->find("hand_iks")) {
        if (!j->is_array() || j->array_val.size() > kMaxSaveAnimIks) return false;
        adv.hand_iks.resize(j->array_val.size());
        for (size_t i = 0u; i < j->array_val.size(); ++i) {
            if (!json_to_hand_ik(&j->array_val[i], adv.hand_iks[i])) return false;
        }
    }
    if (const JsonValue* j = v->find("graph_motion_matcher")) {
        SaveMotionMatcherState m{};
        if (!json_to_motion_matcher(j, m)) return false;
        adv.graph_motion_matcher = m;
    }
    if (const JsonValue* j = v->find("graph_inertializer")) {
        SaveInertializerState in{};
        if (!json_to_inertializer(j, in)) return false;
        adv.graph_inertializer = std::move(in);
    }
    if (const JsonValue* j = v->find("graph_foot_placement")) {
        SaveFootPlacementState fp{};
        if (!json_to_foot_placement(j, fp)) return false;
        adv.graph_foot_placement = fp;
    }
    if (const JsonValue* j = v->find("graph_aim_iks")) {
        if (!j->is_array() || j->array_val.size() > kMaxSaveAnimIks) return false;
        adv.graph_aim_iks.resize(j->array_val.size());
        for (size_t i = 0u; i < j->array_val.size(); ++i) {
            if (!json_to_aim_ik(&j->array_val[i], adv.graph_aim_iks[i])) return false;
        }
    }
    if (const JsonValue* j = v->find("graph_hand_iks")) {
        if (!j->is_array() || j->array_val.size() > kMaxSaveAnimIks) return false;
        adv.graph_hand_iks.resize(j->array_val.size());
        for (size_t i = 0u; i < j->array_val.size(); ++i) {
            if (!json_to_hand_ik(&j->array_val[i], adv.graph_hand_iks[i])) return false;
        }
    }
    if (const JsonValue* j = v->find("control_rig")) {
        SaveControlRigState cr{};
        if (!json_to_control_rig_state(j, cr)) return false;
        adv.control_rig = std::move(cr);
    }
    if (const JsonValue* j = v->find("motion_warper")) {
        SaveMotionWarpState mw{};
        if (!json_to_motion_warper_state(j, mw)) return false;
        adv.motion_warper = std::move(mw);
    }
    return true;
}

bool validate_adv_anim_state(const SaveAdvancedAnimState& adv) noexcept {
    auto ok_unit = [](float v) noexcept { return is_finite_f(v) && v >= 0.0f && v <= 1.0f; };
    auto ok_mm = [&](const SaveMotionMatcherState& m) noexcept {
        return ok_unit(m.blend_weight) &&
               is_finite_f(m.current_time_sec) && is_finite_f(m.time_since_last_search) &&
               is_finite_f(m.search_interval_sec) && m.search_interval_sec >= 0.0f &&
               is_finite_f(m.continue_cost_bias) &&
               is_finite_f3(m.desired_velocity_world) && is_finite_f3(m.desired_facing_world) &&
               is_finite_f(m.weight_traj_pos) && m.weight_traj_pos >= 0.0f &&
               is_finite_f(m.weight_traj_dir) && m.weight_traj_dir >= 0.0f &&
               is_finite_f(m.weight_pose_pos) && m.weight_pose_pos >= 0.0f &&
               is_finite_f(m.weight_pose_vel) && m.weight_pose_vel >= 0.0f &&
               is_finite_f(m.weight_hip_vel) && m.weight_hip_vel >= 0.0f &&
               is_finite_f(m.inertialize_half_life_sec) && m.inertialize_half_life_sec > 0.0f &&
               is_finite_f(m.last_search_cost) && ok_unit(m.last_pruned_ratio) &&
               is_finite_f2(m.pred_vel_xz) && is_finite_f2(m.pred_acc_xz) &&
               is_finite_f(m.pred_facing_yaw) && is_finite_f(m.pred_yaw_vel) &&
               is_finite_f(m.pred_vel_half_life) && m.pred_vel_half_life > 0.0f &&
               is_finite_f(m.pred_facing_half_life) && m.pred_facing_half_life > 0.0f &&
               is_finite_f3(m.fl_left_pole) && is_finite_f3(m.fl_right_pole) &&
               is_finite_f(m.fl_unlock_blend_sec) && m.fl_unlock_blend_sec > 0.0f &&
               is_finite_f(m.fl_max_stretch_m) && m.fl_max_stretch_m > 0.0f &&
               is_finite_f3(m.fl_left.locked_world_pos) && ok_unit(m.fl_left.lock_weight) &&
               is_finite_f(m.fl_left.last_skate_m) && m.fl_left.last_skate_m >= 0.0f &&
               is_finite_f3(m.fl_right.locked_world_pos) && ok_unit(m.fl_right.lock_weight) &&
               is_finite_f(m.fl_right.last_skate_m) && m.fl_right.last_skate_m >= 0.0f &&
               is_finite_f(m.fl_max_skate_m) && m.fl_max_skate_m >= 0.0f;
    };
    auto ok_in = [](const SaveInertializerState& in) noexcept {
        if (in.mode > 1u || !is_finite_f(in.half_life_sec) || in.half_life_sec <= 0.0f ||
            !is_finite_f(in.duration_sec) || in.duration_sec <= 0.0f ||
            !is_finite_f(in.elapsed_sec) || !is_finite_f(in.prev_dt) ||
            in.offsets.size() > kMaxSaveAdvAnimJoints ||
            in.prev_output_pose.size() > kMaxSaveAdvAnimJoints ||
            in.prev_output_vel.size() > kMaxSaveAdvAnimJoints) {
            return false;
        }
        for (const auto& o : in.offsets) {
            if (!is_finite_f3(o.pos) || !is_finite_f3(o.pos_vel) ||
                !is_finite_f3(o.rot_vec) || !is_finite_f3(o.rot_vel) ||
                !is_finite_f3(o.scale) || !is_finite_f3(o.scale_vel) ||
                !is_finite_f3(o.pos_x0) || !is_finite_f3(o.pos_v0) ||
                !is_finite_f3(o.rot_x0) || !is_finite_f3(o.rot_v0) ||
                !is_finite_f3(o.scale_x0) || !is_finite_f3(o.scale_v0)) {
                return false;
            }
        }
        for (const auto& p : in.prev_output_pose) {
            if (!is_finite_f3(p.position) || !is_valid_quat(p.rotation) || !is_finite_f3(p.scale)) return false;
        }
        for (const auto& vel : in.prev_output_vel) {
            if (!is_finite_f3(vel.linear_vel) || !is_finite_f3(vel.angular_vel) || !is_finite_f3(vel.scale_vel)) return false;
        }
        return true;
    };
    auto ok_fp = [&](const SaveFootPlacementState& fp) noexcept {
        return is_finite_f3(fp.left_knee_pole_local) && is_finite_f3(fp.right_knee_pole_local) &&
               is_finite_f(fp.foot_height_offset) && is_finite_f(fp.ray_start_height) && is_finite_f(fp.ray_length) &&
               is_finite_f(fp.max_step_up) && fp.max_step_up >= 0.0f &&
               is_finite_f(fp.max_step_down) && fp.max_step_down >= 0.0f &&
               is_finite_f(fp.pelvis_half_life_sec) && fp.pelvis_half_life_sec > 0.0f &&
               is_finite_f(fp.foot_offset_half_life_sec) && fp.foot_offset_half_life_sec > 0.0f &&
               is_finite_f(fp.ankle_align_half_life_sec) && fp.ankle_align_half_life_sec > 0.0f &&
               is_finite_f(fp.max_ankle_pitch_deg) && is_finite_f(fp.max_ankle_roll_deg) && ok_unit(fp.weight) &&
               is_finite_f(fp.pelvis_offset_y) && is_finite_f(fp.pelvis_offset_vel_y) &&
               is_finite_f(fp.left_foot_offset_y) && is_finite_f(fp.left_foot_vel_y) &&
               is_finite_f(fp.right_foot_offset_y) && is_finite_f(fp.right_foot_vel_y) &&
               is_finite_f3(fp.left_ground_normal) && is_finite_f3(fp.right_ground_normal) &&
               is_finite_f(fp.left_ankle_pitch_rad) && is_finite_f(fp.left_ankle_pitch_vel) &&
               is_finite_f(fp.left_ankle_roll_rad) && is_finite_f(fp.left_ankle_roll_vel) &&
               is_finite_f(fp.right_ankle_pitch_rad) && is_finite_f(fp.right_ankle_pitch_vel) &&
               is_finite_f(fp.right_ankle_roll_rad) && is_finite_f(fp.right_ankle_roll_vel);
    };
    auto ok_aim = [&](const SaveAimIkEntry& a) noexcept {
        if (a.chain_joints.size() > kMaxSaveAdvAnimJoints || a.bone_weights.size() > kMaxSaveAdvAnimJoints) return false;
        for (float w : a.bone_weights) if (!is_finite_f(w) || w < 0.0f) return false;
        return is_finite_f3(a.local_aim_axis) && is_finite_f3(a.local_up_axis) && is_finite_f3(a.target_world_pos) &&
               is_finite_f(a.max_yaw_deg) && is_finite_f(a.max_pitch_deg) && is_finite_f(a.deadzone_deg) &&
               is_finite_f(a.behind_fade_start_deg) && is_finite_f(a.behind_fade_end_deg) &&
               is_finite_f(a.half_life_sec) && a.half_life_sec > 0.0f && ok_unit(a.weight) &&
               is_finite_f(a.current_yaw_rad) && is_finite_f(a.yaw_vel_rad) &&
               is_finite_f(a.current_pitch_rad) && is_finite_f(a.pitch_vel_rad) && ok_unit(a.effective_weight);
    };
    auto ok_hand = [&](const SaveHandIkEntry& h) noexcept {
        return is_finite_f3(h.target_world_pos) && is_valid_quat(h.target_world_rot) &&
               is_finite_f3(h.elbow_pole_local) &&
               is_finite_f3(h.target_socket_local_pos) && is_valid_quat(h.target_socket_local_rot) &&
               is_finite_f(h.max_reach_ratio) && h.max_reach_ratio > 0.0f && h.max_reach_ratio <= 1.0f &&
               is_finite_f(h.engage_blend_sec) && h.engage_blend_sec > 0.0f &&
               is_finite_f(h.release_blend_sec) && h.release_blend_sec > 0.0f &&
               ok_unit(h.weight) && ok_unit(h.blend_alpha) &&
               is_finite_f3(h.last_resolved_world_pos) && is_valid_quat(h.last_resolved_world_rot) &&
               is_finite_f(h.last_final_error);
    };

    if (adv.motion_matcher && !ok_mm(*adv.motion_matcher)) return false;
    if (adv.inertializer && !ok_in(*adv.inertializer)) return false;
    if (adv.foot_placement && !ok_fp(*adv.foot_placement)) return false;
    if (adv.aim_iks.size() > kMaxSaveAnimIks || adv.hand_iks.size() > kMaxSaveAnimIks) return false;
    for (const auto& a : adv.aim_iks) if (!ok_aim(a)) return false;
    for (const auto& h : adv.hand_iks) if (!ok_hand(h)) return false;

    if (adv.graph_motion_matcher && !ok_mm(*adv.graph_motion_matcher)) return false;
    if (adv.graph_inertializer && !ok_in(*adv.graph_inertializer)) return false;
    if (adv.graph_foot_placement && !ok_fp(*adv.graph_foot_placement)) return false;
    if (adv.graph_aim_iks.size() > kMaxSaveAnimIks || adv.graph_hand_iks.size() > kMaxSaveAnimIks) return false;
    for (const auto& a : adv.graph_aim_iks) if (!ok_aim(a)) return false;
    for (const auto& h : adv.graph_hand_iks) if (!ok_hand(h)) return false;

    if (adv.control_rig) {
        const auto& cr = *adv.control_rig;
        if (cr.springs.size() > kMaxSaveControlRigNodes ||
            cr.aims.size() > kMaxSaveControlRigNodes ||
            cr.overrides.size() > kMaxSaveControlRigNodes) {
            return false;
        }
        constexpr uint64_t kMaxSaveControlRigAccumTicks = 10ULL * 1440000ULL;
        for (const auto& s : cr.springs) {
            if (!is_finite_f3(s.tip_pos) || !is_finite_f3(s.tip_vel) || !is_finite_f3(s.last_anchor_pos) ||
                s.accum_ticks > kMaxSaveControlRigAccumTicks) {
                return false;
            }
        }
        for (const auto& a : cr.aims) {
            if (!is_finite_f(a.current_yaw_rad) || !is_finite_f(a.current_pitch_rad)) return false;
        }
        for (const auto& ov : cr.overrides) {
            if (ov.has_target_pos && !is_finite_f3(ov.target_pos)) return false;
            if (ov.has_pole_vector && !is_finite_f3(ov.pole_vector)) return false;
            if (ov.has_weight && !ok_unit(ov.weight)) return false;
            if (ov.has_floor_height && !is_finite_f(ov.floor_height)) return false;
        }
    }
    if (adv.motion_warper) {
        const auto& mw = *adv.motion_warper;
        if ((mw.active_window_index != UINT32_MAX && mw.active_window_index >= kMaxSaveMotionWarpWindows) ||
            !is_finite_f(mw.current_time_sec) || mw.current_time_sec < 0.0f ||
            !is_finite_f(mw.prev_time_sec) || mw.prev_time_sec < 0.0f ||
            mw.last_status > 4u || mw.last_collision_status > 4u ||
            !is_finite_f3(mw.window_start_pos) || !is_valid_quat(mw.window_start_rot) ||
            !is_finite_f3(mw.last_resolved_target_pos) || !is_valid_quat(mw.last_resolved_target_rot) ||
            !is_finite_f3(mw.last_warped_delta_pos) || !is_valid_quat(mw.last_warped_delta_rot) ||
            !is_finite_f3(mw.accumulated_warp_offset) || !is_finite_f3(mw.last_hand_ik_world_pos) ||
            mw.targets.size() > kMaxSaveMotionWarpTargets) {
            return false;
        }
        for (const SaveMotionWarpTarget& t : mw.targets) {
            if (t.name.empty() || t.name.size() > kMaxSaveMotionWarpNameBytes ||
                !is_finite_f3(t.position) || !is_valid_quat(t.rotation) ||
                !is_finite_f3(t.local_offset) || !is_valid_quat(t.local_rot_offset) ||
                !is_finite_f(t.approach_distance) || t.approach_distance < 0.0f ||
                !is_finite_f3(t.facing_pos) || !is_finite_f3(t.hand_ik_world_pos)) {
                return false;
            }
        }
    }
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
        data.meta.clock_accumulator < -1e-4 ||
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
    if (data.meta.world_origin) {
        if (auto wst = validate_world_origin_state(data.meta.world_origin->to_origin_state()); !wst) {
            return fail("Invalid world_origin in save metadata: " + wst.error().message);
        }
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
        if (sq.schema_version == 0u || sq.schema_version > 2u) {
            return fail("Invalid sequence schema_version in save metadata");
        }
        if (!is_finite_f(sq.post_exposure) || sq.post_exposure <= 0.0f || sq.post_exposure > 64.0f ||
            !is_finite_f(sq.post_dof_focus_dist) || sq.post_dof_focus_dist <= 0.0f || sq.post_dof_focus_dist > 1e5f ||
            !is_finite_f(sq.post_dof_aperture) || sq.post_dof_aperture < 0.0f || sq.post_dof_aperture > 64.0f ||
            !is_finite_f(sq.post_dof_focal_length) || sq.post_dof_focal_length < 10.0f || sq.post_dof_focal_length > 1000.0f ||
            !is_finite_f(sq.post_bloom_intensity) || sq.post_bloom_intensity > 32.0f ||
            !is_finite_f(sq.post_letterbox_aspect) || sq.post_letterbox_aspect < 0.0f || sq.post_letterbox_aspect > 10.0f ||
            !is_finite_f(sq.post_fade_rgba.x) || !is_finite_f(sq.post_fade_rgba.y) ||
            !is_finite_f(sq.post_fade_rgba.z) || !is_finite_f(sq.post_fade_rgba.w)) {
            return fail("Invalid sequence v2 post-process state in save metadata");
        }
        if (sq.active_subtitles.size() > kMaxSaveSequenceSubtitles ||
            sq.active_material_params.size() > kMaxSaveSequenceParams ||
            sq.active_anim_blends.size() > kMaxSaveSequenceAnimBlends) {
            return fail("Sequence v2 state arrays exceed limits in save metadata");
        }
        for (const auto& sub : sq.active_subtitles) {
            if (sub.speaker.size() > kMaxSaveStringBytes || sub.text.size() > kMaxSaveStringBytes ||
                !is_finite_f(sub.start_sec) || !is_finite_f(sub.end_sec) || sub.end_sec < sub.start_sec ||
                !is_finite_f(sub.color.x) || !is_finite_f(sub.color.y) ||
                !is_finite_f(sub.color.z) || !is_finite_f(sub.color.w)) {
                return fail("Invalid sequence active_subtitle in save metadata");
            }
        }
        for (const auto& mp : sq.active_material_params) {
            if (mp.target_entity.size() > kMaxSaveStringBytes || mp.param_name.size() > kMaxSaveStringBytes ||
                (mp.value_kind != 0u && mp.value_kind != 2u && mp.value_kind != 3u) ||
                !is_finite_f(mp.value.x) || !is_finite_f(mp.value.y) ||
                !is_finite_f(mp.value.z) || !is_finite_f(mp.value.w)) {
                return fail("Invalid sequence active_material_param in save metadata");
            }
        }
        for (const auto& ab : sq.active_anim_blends) {
            if (ab.target_entity.size() > kMaxSaveStringBytes || ab.param_name.size() > kMaxSaveStringBytes ||
                !is_finite_f(ab.clip_time_sec) || !is_finite_f(ab.layer_weight) ||
                !is_finite_f(ab.param_value) || !is_finite_f(ab.morph_weight)) {
                return fail("Invalid sequence active_anim_blend in save metadata");
            }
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
            if (cc.has_extended_cc_state) {
                if (!is_finite_f(cc.controller_vy) || !is_finite_f(cc.yaw) ||
                    !is_finite_f3(cc.last_ground_pos) || !is_valid_quat(cc.last_ground_rot) ||
                    cc.prev_triggers.size() > kMaxSavePhysicsPairs) {
                    return fail("Invalid extended CharacterController field");
                }
                for (const auto& tr : cc.prev_triggers) {
                    if (!is_finite_f3(tr.normal) || !is_finite_f3(tr.point)) {
                        return fail("Invalid CharacterController trigger overlap");
                    }
                }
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
            auto validate_sm = [&](const SaveAnimSmState& sm) -> bool {
                if (!is_finite_f(sm.current_time) || !is_finite_f(sm.next_time) ||
                    !is_finite_f(sm.transition_duration) || !is_finite_f(sm.transition_elapsed) ||
                    sm.params.size() > kMaxSaveAnimParams) {
                    return false;
                }
                for (const auto& p : sm.params) {
                    if (p.name.size() > kMaxSaveStringBytes || p.type > 2u || !is_finite_f(p.float_val)) {
                        return false;
                    }
                }
                return true;
            };
            for (const SaveAnimLayerState& lyr : sk.layers) {
                if (!is_finite_f(lyr.time_sec) || !is_finite_f(lyr.speed) ||
                    !is_finite_f(lyr.weight) || lyr.weight < 0.0f || lyr.weight > 1.0f ||
                    !is_finite_f(lyr.param_1d) || !is_finite_f2(lyr.param_2d) ||
                    !is_finite_f(lyr.blend_phase)) {
                    return fail("Invalid AnimLayer field");
                }
                if (lyr.state_machine && !validate_sm(*lyr.state_machine)) {
                    return fail("Invalid AnimLayer state_machine");
                }
            }
            if (sk.state_machine && !validate_sm(*sk.state_machine)) {
                return fail("Invalid SkinnedMesh state_machine");
            }
            if (sk.anim_graph) {
                const auto& ag = *sk.anim_graph;
                if (!is_finite_d(ag.current_time_sec) || !is_finite_d(ag.current_phase) ||
                    !is_finite_d(ag.next_time_sec) || !is_finite_d(ag.next_phase) ||
                    !is_finite_d(ag.transition_elapsed) || !is_finite_d(ag.transition_duration) ||
                    ag.layers.size() > kMaxSaveAnimLayers || ag.params.size() > kMaxSaveAnimParams ||
                    ag.two_bone_iks.size() > kMaxSaveAnimIks || ag.fabrik_iks.size() > kMaxSaveAnimIks) {
                    return fail("Invalid AnimGraph state");
                }
                for (const auto& l : ag.layers) {
                    if (!is_finite_d(l.time_sec) || !is_finite_d(l.phase) || !is_finite_f(l.weight)) {
                        return fail("Invalid AnimGraph layer state");
                    }
                }
                for (const auto& p : ag.params) {
                    if (!is_finite_f(p.float_val)) return fail("Invalid AnimGraph param");
                }
                for (const auto& ik : ag.two_bone_iks) {
                    if (!is_finite_f3(ik.target_pos) || !is_finite_f3(ik.pole_target) || !is_finite_f(ik.weight)) {
                        return fail("Invalid AnimGraph TwoBone IK state");
                    }
                }
                for (const auto& ik : ag.fabrik_iks) {
                    if (!is_finite_f3(ik.target_pos) || !is_finite_f(ik.weight)) {
                        return fail("Invalid AnimGraph FABRIK IK state");
                    }
                }
            }
            if (sk.morph_weights.size() > kMaxSaveMorphTargets ||
                sk.morph_overrides.size() > kMaxSaveMorphTargets ||
                sk.two_bone_iks.size() > kMaxSaveAnimIks ||
                sk.fabrik_iks.size() > kMaxSaveAnimIks) {
                return fail("SkinnedMesh extended arrays exceed limit");
            }
            for (float mw : sk.morph_weights) {
                if (!is_finite_f(mw)) return fail("Non-finite morph_weight");
            }
            for (const auto& mo : sk.morph_overrides) {
                if (!is_finite_f(mo.weight)) return fail("Non-finite morph_override");
            }
            if (sk.has_root_motion_state) {
                if (!is_finite_f3(sk.last_root_motion_pos) || !is_valid_quat(sk.last_root_motion_rot) ||
                    !is_finite_f3(sk.pending_root_motion_pos) || !is_valid_quat(sk.pending_root_motion_rot)) {
                    return fail("Invalid SkinnedMesh root_motion state");
                }
            }
            for (const auto& ik : sk.two_bone_iks) {
                if (!is_finite_f3(ik.target_pos) || !is_finite_f3(ik.pole_target) ||
                    !is_finite_f(ik.weight) || !is_finite_f(ik.max_extension_ratio)) {
                    return fail("Invalid entity TwoBone IK state");
                }
            }
            for (const auto& ik : sk.fabrik_iks) {
                if (ik.chain_joints.size() > 1024u || ik.max_cone_angles_deg.size() > 1024u ||
                    !is_finite_f3(ik.target_pos) || !is_finite_f(ik.tolerance) ||
                    !is_finite_f(ik.weight) || !is_finite_f(ik.default_max_cone_angle_deg)) {
                    return fail("Invalid entity FABRIK IK state");
                }
                for (float ca : ik.max_cone_angles_deg) {
                    if (!is_finite_f(ca)) return fail("Non-finite FABRIK cone angle");
                }
            }
            if (sk.advanced_anim && !validate_adv_anim_state(*sk.advanced_anim)) {
                return fail("Invalid SkinnedMesh advanced animation state");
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
            if (au.has_extended_audio_state && (!is_finite_d(au.playhead_frame) || au.playhead_frame < 0.0)) {
                return fail("Invalid AudioSource playhead_frame");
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
            if (sc.has_extended_vm_state) {
                if (sc.vm_entity_regs.size() > kMaxSaveVmRegs ||
                    sc.vm_string_regs.size() > kMaxSaveVmRegs ||
                    sc.vm_dynamic_strings.size() > kMaxSaveVmStrings ||
                    !is_finite_f(sc.last_event_float)) {
                    return fail("Invalid extended Script VM state");
                }
                for (const std::string& ds : sc.vm_dynamic_strings) {
                    if (ds.size() > kMaxSaveStringBytes) {
                        return fail("Script VM dynamic string exceeds limit");
                    }
                }
            }
        }
        if (ent.ai_agent) {
            const auto& ai = *ent.ai_agent;
            if (ai.has_facing && !is_finite_f3(ai.facing)) {
                return fail("Non-finite AiAgent facing");
            }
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

    if (data.physics_active_pairs.size() > kMaxSavePhysicsPairs) {
        return fail("physics_active_pairs exceeds limit");
    }
    for (const auto& ap : data.physics_active_pairs) {
        if (!is_finite_f3(ap.normal) || !is_finite_f3(ap.point) || !is_finite_f(ap.impulse)) {
            return fail("Invalid physics_active_pair in save data");
        }
    }

    if (data.physics_joints.size() > kMaxSavePhysicsJoints) {
        return fail("physics_joints exceeds limit");
    }
    for (const auto& j : data.physics_joints) {
        if (j.type > 4u || !is_finite_f3(j.local_anchor_a) || !is_finite_f3(j.local_anchor_b) ||
            !is_finite_f3(j.local_axis_a) || !is_finite_f3(j.local_axis_b) ||
            !is_valid_quat(j.reference_rotation) || !is_valid_quat(j.q_ref) ||
            !is_finite_f(j.desc_rest_length) || !is_finite_f(j.min_distance) || !is_finite_f(j.max_distance) ||
            !is_finite_f(j.lower_limit) || !is_finite_f(j.upper_limit) ||
            !is_finite_f(j.motor_target_velocity) || !is_finite_f(j.max_motor_force) ||
            !is_finite_f(j.compliance) || !is_finite_f(j.damping) || !is_finite_f(j.break_force) ||
            !is_finite_f(j.rest_length) || !is_finite_f(j.lambda_limit) || !is_finite_f(j.lambda_motor) ||
            !is_finite_f(j.lambda_lin[0]) || !is_finite_f(j.lambda_lin[1]) || !is_finite_f(j.lambda_lin[2]) ||
            !is_finite_f(j.lambda_ang[0]) || !is_finite_f(j.lambda_ang[1]) || !is_finite_f(j.lambda_ang[2])) {
            return fail("Invalid physics_joint in save data");
        }
    }

    if (data.particles) {
        const auto& ps = *data.particles;
        if (ps.emitters.size() > kMaxSaveParticleEmitters ||
            ps.pre_sync_entity_bursts.size() > kMaxSavePendingEvents ||
            ps.pre_sync_name_bursts.size() > kMaxSavePendingEvents) {
            return fail("Particle snapshot exceeds bounds");
        }
        for (const auto& em : ps.emitters) {
            if (em.entity_name.size() > kMaxSaveStringBytes ||
                !is_finite_f(em.spawn_accum) || !is_finite_f(em.burst_timer) ||
                em.parent_cap > kMaxSaveParticlesPerEmitter ||
                em.sub_slots > 8u ||
                em.particles.size() > kMaxSaveParticlesPerEmitter ||
                em.pending_bursts.size() > kMaxSavePendingEvents ||
                em.ribbon_points.size() > kMaxSaveRibbonPoints) {
                return fail("Invalid particle emitter snapshot");
            }
            const uint64_t expected_slots =
                static_cast<uint64_t>(em.parent_cap) * (1ULL + static_cast<uint64_t>(em.sub_slots));
            if (expected_slots > kMaxSaveParticlesPerEmitter ||
                expected_slots != static_cast<uint64_t>(em.particles.size()) ||
                (em.parent_cap == 0u ? em.ring_cursor != 0u : em.ring_cursor >= em.parent_cap) ||
                em.alive_count > em.particles.size()) {
                return fail("Inconsistent particle emitter layout in save data");
            }
            for (const auto& p : em.particles) {
                if (!is_finite_f4(p.pos_age) || !is_finite_f4(p.vel_lifetime) ||
                    !is_finite_f4(p.color) || !is_finite_f4(p.size_rot_ang_flags)) {
                    return fail("Non-finite particle record in save data");
                }
            }
            for (const auto& b : em.pending_bursts) {
                if (!is_finite_f3(b.override_pos)) return fail("Non-finite particle burst pos");
            }
            for (const auto& rp : em.ribbon_points) {
                if (!is_finite_f3(rp.position) || !is_finite_f(rp.age) || !is_finite_f(rp.max_age)) {
                    return fail("Non-finite ribbon point");
                }
            }
        }
        if (ps.vfx_graphs.size() > kMaxSaveVfxGraphs) {
            return fail("VFX graph snapshot count exceeds bounds");
        }
        for (const auto& vg : ps.vfx_graphs) {
            if (vg.entity_name.size() > kMaxSaveStringBytes ||
                vg.source_uri.size() > kMaxSaveStringBytes ||
                vg.asset_json.size() > kMaxSaveStringBytes ||
                vg.last_reload_error.size() > kMaxSaveStringBytes ||
                (vg.initialized && vg.asset_json.empty()) ||
                !is_finite_f3(vg.origin_pos) || !is_valid_quat(vg.origin_rot) ||
                !is_finite_f(vg.elapsed_sec) || vg.elapsed_sec < 0.0f ||
                vg.stages.size() > kMaxSaveVfxStages) {
                return fail("Invalid vfx_graph entry in save data");
            }
            for (const auto& st : vg.stages) {
                if (!is_finite_f(st.live_override.spawn_rate_scale) ||
                    !is_finite_f(st.live_override.curl_strength) ||
                    !is_finite_f(st.live_override.soft_fade_dist) ||
                    !is_finite_f(st.elapsed_sec) || st.elapsed_sec < 0.0f ||
                    !is_finite_f(st.spawn_accum) || st.spawn_accum < 0.0f ||
                    !is_finite_f(st.uv_scroll_offset) ||
                    st.particles.size() > kMaxSaveParticlesPerEmitter ||
                    st.particle_depths.size() != st.particles.size() ||
                    st.mesh_states.size() > kMaxSaveParticlesPerEmitter ||
                    st.pending_bursts.size() > kMaxSavePendingEvents ||
                    st.ribbon_points.size() > kMaxSaveRibbonPoints ||
                    st.alive_count > st.particles.size()) {
                    return fail("Invalid vfx_graph stage in save data");
                }
                for (const auto& p : st.particles) {
                    if (!is_finite_f4(p.pos_age) || !is_finite_f4(p.vel_lifetime) ||
                        !is_finite_f4(p.color) || !is_finite_f4(p.size_rot_ang_flags)) {
                        return fail("Non-finite vfx_graph particle record");
                    }
                }
                for (const auto& ms : st.mesh_states) {
                    if (!is_valid_quat(ms.rotation) || !is_finite_f3(ms.angular_vel) ||
                        !is_finite_f(ms.scale) || ms.scale <= 0.0f) {
                        return fail("Invalid vfx_graph mesh_state");
                    }
                }
                for (const auto& pb : st.pending_bursts) {
                    if (!is_finite_f3(pb.override_pos) || !is_finite_f3(pb.inherited_vel) ||
                        !is_finite_f(pb.speed_scale) || pb.speed_scale < 0.0f) {
                        return fail("Invalid vfx_graph pending_burst");
                    }
                }
                for (const auto& rp : st.ribbon_points) {
                    if (!is_finite_f3(rp.position) || !is_finite_f(rp.age) || rp.age < 0.0f ||
                        !is_finite_f(rp.max_age) || rp.max_age <= 0.0f) {
                        return fail("Invalid vfx_graph ribbon_point");
                    }
                }
            }
        }
    }

    if (data.crowd) {
        const auto& cr = *data.crowd;
        if (cr.max_agents > kMaxSaveCrowdAgents ||
            cr.agents.size() > kMaxSaveCrowdAgents ||
            (!cr.agents.empty() && cr.agents.size() > cr.max_agents)) {
            return fail("Crowd snapshot exceeds agent limit");
        }
        for (const auto& ag : cr.agents) {
            if (ag.entity_name.size() > kMaxSaveStringBytes || ag.state > 4u ||
                (ag.handle != UINT32_MAX && ag.handle >= cr.max_agents) ||
                !is_finite_f(ag.radius) || !is_finite_f(ag.height) ||
                !is_finite_f(ag.max_speed) || !is_finite_f(ag.max_acceleration) ||
                !is_finite_f(ag.avoidance_horizon) || !is_finite_f(ag.separation_weight) ||
                !is_finite_f(ag.arrival_tolerance) || !is_finite_f3(ag.search_extents) ||
                !is_finite_f3(ag.position) || !is_finite_f3(ag.velocity) ||
                !is_finite_f3(ag.desired_velocity) || !is_finite_f3(ag.target) ||
                !is_finite_f(ag.path_total_length) ||
                ag.waypoints.size() > kMaxSaveCrowdWaypoints ||
                ag.poly_corridor.size() > kMaxSaveCrowdWaypoints ||
                ag.waypoint_index > ag.waypoints.size()) {
                return fail("Invalid crowd agent snapshot");
            }
            for (const auto& wp : ag.waypoints) {
                if (!is_finite_f3(wp.position)) return fail("Non-finite crowd waypoint");
            }
        }
    }

    if (data.input_buffer) {
        const auto& ib = *data.input_buffer;
        if (!is_finite_f(ib.buffer_window_sec) || ib.buffer_window_sec < 0.0f ||
            !is_finite_f2(ib.mouse_pos) ||
            ib.buffered_press_ttl.size() > 64u || ib.axes.size() > 64u ||
            ib.held_keys.size() > 512u || ib.pending_key_pressed.size() > 512u ||
            ib.pending_key_released.size() > 512u || ib.step_key_pressed.size() > 512u ||
            ib.step_key_released.size() > 512u ||
            ib.pending_text_input.size() > kMaxSaveStringBytes ||
            ib.step_text_input.size() > kMaxSaveStringBytes) {
            return fail("Invalid input_buffer snapshot");
        }
        for (float t : ib.buffered_press_ttl) {
            if (!is_finite_f(t) || t < 0.0f) return fail("Invalid input_buffer ttl");
        }
        for (float ax : ib.axes) {
            if (!is_finite_f(ax)) return fail("Non-finite input_buffer axis");
        }
    }

    if (data.ai_pending_sounds.size() > kMaxSavePendingEvents ||
        data.script_pending_events.size() > kMaxSavePendingEvents ||
        data.plugin_states.size() > kMaxSavePluginStates) {
        return fail("Pending events or plugin states exceed bounds");
    }
    for (const auto& s : data.ai_pending_sounds) {
        if (!is_finite_f3(s.position) || !is_finite_f(s.loudness) || s.tag.size() > kMaxSaveStringBytes) {
            return fail("Invalid ai_pending_sound in save data");
        }
    }
    for (const auto& ev : data.script_pending_events) {
        if (!is_finite_f(ev.float_arg) ||
            ev.event_name.size() > kMaxSaveStringBytes ||
            ev.string_arg.size() > kMaxSaveStringBytes) {
            return fail("Invalid script_pending_event in save data");
        }
    }
    for (const auto& ps : data.plugin_states) {
        if (ps.plugin_name.empty() || ps.plugin_name.size() > kMaxSaveStringBytes ||
            ps.data.size() > kMaxSaveBlobBytes) {
            return fail("Invalid plugin_state in save data");
        }
    }

    if (data.destruction_env.has_value()) {
        const SaveDestructionEnvState& de = *data.destruction_env;
        if (de.max_active_debris == 0u || de.max_active_debris > kMaxSaveDebris ||
            !is_finite_f(de.debris_lifetime_sec) || de.debris_lifetime_sec <= 0.0f ||
            de.destructibles.size() > kMaxSaveDestructibles ||
            de.debris_pool.size() > de.max_active_debris ||
            de.max_foliage_bends == 0u || de.max_foliage_bends > kMaxSaveFoliageBends ||
            de.max_surface_ripples == 0u || de.max_surface_ripples > kMaxSaveSurfaceRipples ||
            de.foliage_bends.size() > de.max_foliage_bends ||
            de.surface_ripples.size() > de.max_surface_ripples ||
            !is_finite_f(de.water_surface_y)) {
            return fail("Invalid destruction_env header in save data");
        }
        for (const auto& d : de.destructibles) {
            if (!is_finite_f3(d.anchor_pos) || !is_valid_quat(d.anchor_rot) ||
                !is_finite_f(d.health) || d.health < 0.0f ||
                !is_finite_f(d.max_health) || d.max_health <= 0.0f ||
                !is_finite_f(d.fracture_threshold) || d.fracture_threshold <= 0.0f ||
                !is_finite_f(d.blast_impulse_scale) || d.blast_impulse_scale < 0.0f ||
                !is_finite_f(d.total_mass) || d.total_mass <= 0.0f ||
                !is_finite_f(d.breach_fraction) || d.breach_fraction < 0.0f || d.breach_fraction > 1.0f ||
                !is_finite_f4(d.debris_color) ||
                !is_finite_f(d.debris_metallic) || !is_finite_f(d.debris_roughness) ||
                !is_finite_f3(d.nav_bounds_min) || !is_finite_f3(d.nav_bounds_max) ||
                !is_finite_f3(d.pattern_half_extents) ||
                d.pattern_half_extents.x <= 0.01f || d.pattern_half_extents.y <= 0.01f || d.pattern_half_extents.z <= 0.01f ||
                d.pattern_half_extents.x > 1000.0f || d.pattern_half_extents.y > 1000.0f || d.pattern_half_extents.z > 1000.0f ||
                d.chunk_count < 2u || d.chunk_count > kMaxSaveFractureChunks ||
                d.chunk_health.size() != d.chunk_count ||
                d.chunk_broken.size() != d.chunk_count ||
                d.intact_chunk_entity_ids.size() > kMaxSaveFractureChunks) {
                return fail("Invalid destructible entry in save data");
            }
            for (float ch : d.chunk_health) {
                if (!is_finite_f(ch) || ch < 0.0f) {
                    return fail("Invalid destructible chunk_health in save data");
                }
            }
            for (uint8_t br : d.chunk_broken) {
                if (br > 1u) {
                    return fail("Invalid destructible chunk_broken flag in save data");
                }
            }
        }
        for (const auto& dp : de.debris_pool) {
            if (!is_finite_f(dp.age_sec) || dp.age_sec < 0.0f ||
                !is_finite_f(dp.lifetime_sec) || dp.lifetime_sec <= 0.0f ||
                !is_finite_f3(dp.half_extents) ||
                dp.half_extents.x <= 0.0f || dp.half_extents.y <= 0.0f || dp.half_extents.z <= 0.0f) {
                return fail("Invalid debris_pool entry in save data");
            }
        }
        for (const auto& fb : de.foliage_bends) {
            if (!is_finite_f3(fb.pos) || !is_finite_f3(fb.dir) ||
                !is_finite_f(fb.radius) || fb.radius <= 0.0f ||
                !is_finite_f(fb.strength) || fb.strength < 0.0f ||
                !is_finite_f(fb.decay_rate) || fb.decay_rate < 0.0f ||
                !is_finite_f(fb.age_sec) || fb.age_sec < 0.0f) {
                return fail("Invalid foliage_bend entry in save data");
            }
        }
        for (const auto& sr : de.surface_ripples) {
            if (!is_finite_f3(sr.origin) ||
                !is_finite_f(sr.radius) || sr.radius < 0.0f ||
                !is_finite_f(sr.max_radius) || sr.max_radius <= 0.0f ||
                !is_finite_f(sr.speed) || sr.speed <= 0.0f ||
                !is_finite_f(sr.wavelength) || sr.wavelength < 0.02f ||
                !is_finite_f(sr.amplitude) || sr.amplitude < 0.0f ||
                !is_finite_f(sr.decay) || sr.decay < 0.0f ||
                !is_finite_f(sr.age_sec) || sr.age_sec < 0.0f) {
                return fail("Invalid surface_ripple entry in save data");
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
        if (sq.has_v2_state()) {
            jseq.set("schema_version", sq.schema_version);
            jseq.set("has_cinematic_post", sq.has_cinematic_post);
            jseq.set("post_exposure", static_cast<double>(canonical_f32(sq.post_exposure)));
            jseq.set("post_dof_focus_dist", static_cast<double>(canonical_f32(sq.post_dof_focus_dist)));
            jseq.set("post_dof_aperture", static_cast<double>(canonical_f32(sq.post_dof_aperture)));
            jseq.set("post_dof_focal_length", static_cast<double>(canonical_f32(sq.post_dof_focal_length)));
            jseq.set("post_bloom_intensity", static_cast<double>(canonical_f32(sq.post_bloom_intensity)));
            jseq.set("post_letterbox_aspect", static_cast<double>(canonical_f32(sq.post_letterbox_aspect)));
            JsonValue jfade = JsonValue::make_array();
            jfade.push_back(static_cast<double>(canonical_f32(sq.post_fade_rgba.x)));
            jfade.push_back(static_cast<double>(canonical_f32(sq.post_fade_rgba.y)));
            jfade.push_back(static_cast<double>(canonical_f32(sq.post_fade_rgba.z)));
            jfade.push_back(static_cast<double>(canonical_f32(sq.post_fade_rgba.w)));
            jseq.set("post_fade_rgba", std::move(jfade));

            JsonValue jsubs = JsonValue::make_array();
            for (const auto& sub : sq.active_subtitles) {
                JsonValue js = JsonValue::make_object();
                js.set("start_sec", static_cast<double>(canonical_f32(sub.start_sec)));
                js.set("end_sec", static_cast<double>(canonical_f32(sub.end_sec)));
                js.set("speaker", sub.speaker);
                js.set("text", sub.text);
                JsonValue jc = JsonValue::make_array();
                jc.push_back(static_cast<double>(canonical_f32(sub.color.x)));
                jc.push_back(static_cast<double>(canonical_f32(sub.color.y)));
                jc.push_back(static_cast<double>(canonical_f32(sub.color.z)));
                jc.push_back(static_cast<double>(canonical_f32(sub.color.w)));
                js.set("color", std::move(jc));
                jsubs.push_back(std::move(js));
            }
            jseq.set("active_subtitles", std::move(jsubs));

            JsonValue jmps = JsonValue::make_array();
            for (const auto& mp : sq.active_material_params) {
                JsonValue jm = JsonValue::make_object();
                jm.set("target_entity", mp.target_entity);
                jm.set("param_name", mp.param_name);
                jm.set("value_kind", static_cast<uint32_t>(mp.value_kind));
                JsonValue jv = JsonValue::make_array();
                jv.push_back(static_cast<double>(canonical_f32(mp.value.x)));
                jv.push_back(static_cast<double>(canonical_f32(mp.value.y)));
                jv.push_back(static_cast<double>(canonical_f32(mp.value.z)));
                jv.push_back(static_cast<double>(canonical_f32(mp.value.w)));
                jm.set("value", std::move(jv));
                jmps.push_back(std::move(jm));
            }
            jseq.set("active_material_params", std::move(jmps));

            JsonValue jabs = JsonValue::make_array();
            for (const auto& ab : sq.active_anim_blends) {
                JsonValue ja = JsonValue::make_object();
                ja.set("target_entity", ab.target_entity);
                ja.set("clip_index", ab.clip_index);
                ja.set("has_clip", ab.has_clip);
                ja.set("clip_time_sec", static_cast<double>(canonical_f32(ab.clip_time_sec)));
                ja.set("layer_index", ab.layer_index);
                ja.set("layer_weight", static_cast<double>(canonical_f32(ab.layer_weight)));
                ja.set("param_name", ab.param_name);
                ja.set("param_value", static_cast<double>(canonical_f32(ab.param_value)));
                ja.set("has_param", ab.has_param);
                ja.set("morph_index", ab.morph_index);
                ja.set("morph_weight", static_cast<double>(canonical_f32(ab.morph_weight)));
                ja.set("has_morph", ab.has_morph);
                jabs.push_back(std::move(ja));
            }
            jseq.set("active_anim_blends", std::move(jabs));
        }
        jmeta.set("active_sequence", std::move(jseq));
    }
    if (data.meta.prefab_spawn_seq != 0ULL) jmeta.set("prefab_spawn_seq", u64_to_json(data.meta.prefab_spawn_seq));
    if (data.meta.physics_rng_state != 0ULL) jmeta.set("physics_rng_state", u64_to_json(data.meta.physics_rng_state));
    if (data.meta.ai_rng_state != 0ULL) jmeta.set("ai_rng_state", u64_to_json(data.meta.ai_rng_state));
    if (data.meta.script_rng_state != 0ULL) jmeta.set("script_rng_state", u64_to_json(data.meta.script_rng_state));
    if (has_world_origin_extension(data)) {
        const SaveWorldOriginState& wo = *data.meta.world_origin;
        JsonValue jwo = JsonValue::make_object();
        JsonValue jorig = JsonValue::make_array();
        jorig.push_back(canonical_f64(wo.origin_x));
        jorig.push_back(canonical_f64(wo.origin_y));
        jorig.push_back(canonical_f64(wo.origin_z));
        jwo.set("origin_world_m", std::move(jorig));
        JsonValue jsec = JsonValue::make_array();
        jsec.push_back(i64_to_json(wo.sector_x));
        jsec.push_back(i64_to_json(wo.sector_y));
        jsec.push_back(i64_to_json(wo.sector_z));
        jwo.set("sector", std::move(jsec));
        jwo.set("sector_size_m", canonical_f64(wo.sector_size_m));
        jwo.set("rebase_threshold_m", canonical_f64(wo.rebase_threshold_m));
        jwo.set("rebase_count", u64_to_json(wo.rebase_count));
        JsonValue jdelta = JsonValue::make_array();
        jdelta.push_back(canonical_f64(wo.rebase_delta_x));
        jdelta.push_back(canonical_f64(wo.rebase_delta_y));
        jdelta.push_back(canonical_f64(wo.rebase_delta_z));
        jwo.set("rebase_delta_world_m", std::move(jdelta));
        jwo.set("rebase_y", wo.rebase_y);
        jwo.set("auto_rebase_enabled", wo.auto_rebase_enabled);
        jmeta.set("world_origin", std::move(jwo));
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
            if (cc.has_extended_cc_state) {
                jcc.set("has_extended_cc_state", true);
                jcc.set("controller_vy", static_cast<double>(canonical_f32(cc.controller_vy)));
                jcc.set("yaw", static_cast<double>(canonical_f32(cc.yaw)));
                jcc.set("ground_entity_id", cc.ground_entity_id.is_valid() ? cc.ground_entity_id.to_string() : std::string{});
                jcc.set("last_ground_pos", f3_to_json(cc.last_ground_pos));
                jcc.set("last_ground_rot", quat_to_json(cc.last_ground_rot));
                jcc.set("has_last_ground_pose", cc.has_last_ground_pose);
                JsonValue jtr = JsonValue::make_array();
                for (const auto& tr : cc.prev_triggers) {
                    JsonValue to = JsonValue::make_object();
                    to.set("entity_id", tr.entity_id.is_valid() ? tr.entity_id.to_string() : std::string{});
                    to.set("normal", f3_to_json(tr.normal));
                    to.set("point", f3_to_json(tr.point));
                    jtr.push_back(std::move(to));
                }
                jcc.set("prev_triggers", std::move(jtr));
            }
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
                if (lyr.state_machine) {
                    jl.set("state_machine", anim_sm_to_json(*lyr.state_machine));
                }
                jlyrs.push_back(std::move(jl));
            }
            jsk.set("layers", std::move(jlyrs));
            if (sk.anim_graph) {
                const auto& ag = *sk.anim_graph;
                JsonValue jag = JsonValue::make_object();
                jag.set("current_state", ag.current_state);
                jag.set("next_state", ag.next_state);
                jag.set("in_transition", ag.in_transition);
                jag.set("current_time_sec", canonical_f64(ag.current_time_sec));
                jag.set("current_phase", canonical_f64(ag.current_phase));
                jag.set("next_time_sec", canonical_f64(ag.next_time_sec));
                jag.set("next_phase", canonical_f64(ag.next_phase));
                jag.set("transition_elapsed", canonical_f64(ag.transition_elapsed));
                jag.set("transition_duration", canonical_f64(ag.transition_duration));
                JsonValue jagl = JsonValue::make_array();
                for (const auto& l : ag.layers) {
                    JsonValue lo = JsonValue::make_object();
                    lo.set("time_sec", canonical_f64(l.time_sec));
                    lo.set("phase", canonical_f64(l.phase));
                    lo.set("weight", static_cast<double>(canonical_f32(l.weight)));
                    jagl.push_back(std::move(lo));
                }
                jag.set("layers", std::move(jagl));
                JsonValue jagp = JsonValue::make_array();
                for (const auto& p : ag.params) {
                    JsonValue po = JsonValue::make_object();
                    po.set("float_val", static_cast<double>(canonical_f32(p.float_val)));
                    po.set("int_val", static_cast<double>(p.int_val));
                    po.set("bool_val", p.bool_val);
                    po.set("trigger_pending", p.trigger_pending);
                    jagp.push_back(std::move(po));
                }
                jag.set("params", std::move(jagp));
                JsonValue jagtb = JsonValue::make_array();
                for (const auto& ik : ag.two_bone_iks) {
                    JsonValue io = JsonValue::make_object();
                    io.set("target_pos", f3_to_json(ik.target_pos));
                    io.set("pole_target", f3_to_json(ik.pole_target));
                    io.set("has_pole_target", ik.has_pole_target);
                    io.set("weight", static_cast<double>(canonical_f32(ik.weight)));
                    jagtb.push_back(std::move(io));
                }
                jag.set("two_bone_iks", std::move(jagtb));
                JsonValue jagfb = JsonValue::make_array();
                for (const auto& ik : ag.fabrik_iks) {
                    JsonValue io = JsonValue::make_object();
                    io.set("target_pos", f3_to_json(ik.target_pos));
                    io.set("weight", static_cast<double>(canonical_f32(ik.weight)));
                    jagfb.push_back(std::move(io));
                }
                jag.set("fabrik_iks", std::move(jagfb));
                jsk.set("anim_graph", std::move(jag));
            }
            if (sk.state_machine) {
                jsk.set("state_machine", anim_sm_to_json(*sk.state_machine));
            }
            if (sk.use_state_machine) {
                jsk.set("use_state_machine", true);
            }
            if (!sk.morph_weights.empty()) {
                JsonValue jmw = JsonValue::make_array();
                for (float mw : sk.morph_weights) jmw.push_back(static_cast<double>(canonical_f32(mw)));
                jsk.set("morph_weights", std::move(jmw));
            }
            if (!sk.morph_overrides.empty()) {
                JsonValue jmo = JsonValue::make_array();
                for (const auto& mo : sk.morph_overrides) {
                    JsonValue o = JsonValue::make_object();
                    o.set("target_index", mo.target_index);
                    o.set("weight", static_cast<double>(canonical_f32(mo.weight)));
                    jmo.push_back(std::move(o));
                }
                jsk.set("morph_overrides", std::move(jmo));
            }
            if (sk.has_root_motion_state) {
                jsk.set("has_root_motion_state", true);
                jsk.set("last_root_motion_pos", f3_to_json(sk.last_root_motion_pos));
                jsk.set("last_root_motion_rot", quat_to_json(sk.last_root_motion_rot));
                jsk.set("pending_root_motion_pos", f3_to_json(sk.pending_root_motion_pos));
                jsk.set("pending_root_motion_rot", quat_to_json(sk.pending_root_motion_rot));
            }
            if (!sk.two_bone_iks.empty()) {
                JsonValue jtb = JsonValue::make_array();
                for (const auto& ik : sk.two_bone_iks) {
                    JsonValue o = JsonValue::make_object();
                    o.set("root_joint", ik.root_joint);
                    o.set("mid_joint", ik.mid_joint);
                    o.set("end_joint", ik.end_joint);
                    o.set("target_pos", f3_to_json(ik.target_pos));
                    o.set("pole_target", f3_to_json(ik.pole_target));
                    o.set("use_pole_target", ik.use_pole_target);
                    o.set("weight", static_cast<double>(canonical_f32(ik.weight)));
                    o.set("max_extension_ratio", static_cast<double>(canonical_f32(ik.max_extension_ratio)));
                    jtb.push_back(std::move(o));
                }
                jsk.set("two_bone_iks", std::move(jtb));
            }
            if (!sk.fabrik_iks.empty()) {
                JsonValue jfb = JsonValue::make_array();
                for (const auto& ik : sk.fabrik_iks) {
                    JsonValue o = JsonValue::make_object();
                    JsonValue jc = JsonValue::make_array();
                    for (uint32_t j : ik.chain_joints) jc.push_back(j);
                    o.set("chain_joints", std::move(jc));
                    o.set("target_pos", f3_to_json(ik.target_pos));
                    o.set("tolerance", static_cast<double>(canonical_f32(ik.tolerance)));
                    o.set("max_iterations", ik.max_iterations);
                    o.set("weight", static_cast<double>(canonical_f32(ik.weight)));
                    JsonValue jca = JsonValue::make_array();
                    for (float a : ik.max_cone_angles_deg) jca.push_back(static_cast<double>(canonical_f32(a)));
                    o.set("max_cone_angles_deg", std::move(jca));
                    o.set("default_max_cone_angle_deg", static_cast<double>(canonical_f32(ik.default_max_cone_angle_deg)));
                    jfb.push_back(std::move(o));
                }
                jsk.set("fabrik_iks", std::move(jfb));
            }
            if (sk.advanced_anim && has_adv_anim_det2_ext(sk)) {
                jsk.set("advanced_anim", adv_anim_to_json(*sk.advanced_anim));
            }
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
            if (au.has_extended_audio_state) {
                jau.set("has_extended_audio_state", true);
                jau.set("playhead_frame", canonical_f64(au.playhead_frame));
                jau.set("logical_active", au.logical_active);
            }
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
            if (sc.has_extended_vm_state) {
                jsc.set("has_extended_vm_state", true);
                JsonValue jer = JsonValue::make_array();
                for (const auto& eid : sc.vm_entity_regs) jer.push_back(eid.is_valid() ? eid.to_string() : std::string{});
                jsc.set("vm_entity_regs", std::move(jer));
                JsonValue jsr = JsonValue::make_array();
                for (uint32_t sr : sc.vm_string_regs) jsr.push_back(sr);
                jsc.set("vm_string_regs", std::move(jsr));
                JsonValue jds = JsonValue::make_array();
                for (const std::string& ds : sc.vm_dynamic_strings) jds.push_back(ds);
                jsc.set("vm_dynamic_strings", std::move(jds));
                jsc.set("last_event_entity", sc.last_event_entity.is_valid() ? sc.last_event_entity.to_string() : std::string{});
                jsc.set("last_event_float", static_cast<double>(canonical_f32(sc.last_event_float)));
                jsc.set("last_event_str_idx", sc.last_event_str_idx);
                jsc.set("paused_pc", sc.paused_pc);
                jsc.set("paused_node_id", sc.paused_node_id);
                jsc.set("is_paused", sc.is_paused);
            }
            je.set("script", std::move(jsc));
        }
        if (ent.ai_agent) {
            const auto& ai = *ent.ai_agent;
            JsonValue jai = JsonValue::make_object();
            if (ai.has_facing) {
                jai.set("has_facing", true);
                jai.set("facing", f3_to_json(ai.facing));
            }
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

    // Extended DET2 top-level sections
    if (!data.physics_active_pairs.empty()) {
        JsonValue jap = JsonValue::make_array();
        for (const auto& ap : data.physics_active_pairs) {
            JsonValue o = JsonValue::make_object();
            o.set("entity_a", ap.entity_a.is_valid() ? ap.entity_a.to_string() : std::string{});
            o.set("entity_b", ap.entity_b.is_valid() ? ap.entity_b.to_string() : std::string{});
            o.set("normal", f3_to_json(ap.normal));
            o.set("point", f3_to_json(ap.point));
            o.set("impulse", static_cast<double>(canonical_f32(ap.impulse)));
            o.set("is_trigger", ap.is_trigger);
            jap.push_back(std::move(o));
        }
        root.set("physics_active_pairs", std::move(jap));
    }
    if (!data.physics_joints.empty()) {
        JsonValue jj = JsonValue::make_array();
        for (const auto& j : data.physics_joints) {
            JsonValue o = JsonValue::make_object();
            o.set("type", static_cast<uint32_t>(j.type));
            o.set("entity_a", j.entity_a.is_valid() ? j.entity_a.to_string() : std::string{});
            o.set("entity_b", j.entity_b.is_valid() ? j.entity_b.to_string() : std::string{});
            o.set("local_anchor_a", f3_to_json(j.local_anchor_a));
            o.set("local_anchor_b", f3_to_json(j.local_anchor_b));
            o.set("local_axis_a", f3_to_json(j.local_axis_a));
            o.set("local_axis_b", f3_to_json(j.local_axis_b));
            o.set("reference_rotation", quat_to_json(j.reference_rotation));
            o.set("use_current_relative_rotation", j.use_current_relative_rotation);
            o.set("desc_rest_length", static_cast<double>(canonical_f32(j.desc_rest_length)));
            o.set("min_distance", static_cast<double>(canonical_f32(j.min_distance)));
            o.set("max_distance", static_cast<double>(canonical_f32(j.max_distance)));
            o.set("enable_limits", j.enable_limits);
            o.set("lower_limit", static_cast<double>(canonical_f32(j.lower_limit)));
            o.set("upper_limit", static_cast<double>(canonical_f32(j.upper_limit)));
            o.set("enable_motor", j.enable_motor);
            o.set("motor_target_velocity", static_cast<double>(canonical_f32(j.motor_target_velocity)));
            o.set("max_motor_force", static_cast<double>(canonical_f32(j.max_motor_force)));
            o.set("compliance", static_cast<double>(canonical_f32(j.compliance)));
            o.set("damping", static_cast<double>(canonical_f32(j.damping)));
            o.set("break_force", static_cast<double>(canonical_f32(j.break_force)));
            o.set("collide_connected", j.collide_connected);
            o.set("q_ref", quat_to_json(j.q_ref));
            o.set("rest_length", static_cast<double>(canonical_f32(j.rest_length)));
            o.set("broken", j.broken);
            o.set("lambda_lin", f3_to_json(Float3{j.lambda_lin[0], j.lambda_lin[1], j.lambda_lin[2]}));
            o.set("lambda_ang", f3_to_json(Float3{j.lambda_ang[0], j.lambda_ang[1], j.lambda_ang[2]}));
            o.set("lambda_limit", static_cast<double>(canonical_f32(j.lambda_limit)));
            o.set("lambda_motor", static_cast<double>(canonical_f32(j.lambda_motor)));
            jj.push_back(std::move(o));
        }
        root.set("physics_joints", std::move(jj));
    }
    if (data.particles) {
        const auto& ps = *data.particles;
        JsonValue jps = JsonValue::make_object();
        jps.set("session_rng_seed", u64_to_json(ps.session_rng_seed));
        JsonValue jem = JsonValue::make_array();
        for (const auto& em : ps.emitters) {
            JsonValue o = JsonValue::make_object();
            o.set("entity_id", em.entity_id.is_valid() ? em.entity_id.to_string() : std::string{});
            o.set("entity_name", em.entity_name);
            o.set("parent_cap", em.parent_cap);
            o.set("sub_slots", em.sub_slots);
            o.set("ring_cursor", em.ring_cursor);
            o.set("tick_index", em.tick_index);
            o.set("spawn_accum", static_cast<double>(canonical_f32(em.spawn_accum)));
            o.set("burst_timer", static_cast<double>(canonical_f32(em.burst_timer)));
            o.set("initial_burst_done", em.initial_burst_done);
            o.set("total_spawned", u64_to_json(em.total_spawned));
            o.set("sub_emits", u64_to_json(em.sub_emits));
            o.set("alive_count", em.alive_count);
            JsonValue jp = JsonValue::make_array();
            for (const auto& p : em.particles) {
                JsonValue po = JsonValue::make_object();
                po.set("pos_age", f4_to_json(p.pos_age));
                po.set("vel_lifetime", f4_to_json(p.vel_lifetime));
                po.set("color", f4_to_json(p.color));
                po.set("size_rot_ang_flags", f4_to_json(p.size_rot_ang_flags));
                jp.push_back(std::move(po));
            }
            o.set("particles", std::move(jp));
            JsonValue jb = JsonValue::make_array();
            for (const auto& b : em.pending_bursts) jb.push_back(burst_to_json(b));
            o.set("pending_bursts", std::move(jb));
            JsonValue jr = JsonValue::make_array();
            for (const auto& rp : em.ribbon_points) {
                JsonValue ro = JsonValue::make_object();
                ro.set("position", f3_to_json(rp.position));
                ro.set("age", static_cast<double>(canonical_f32(rp.age)));
                ro.set("max_age", static_cast<double>(canonical_f32(rp.max_age)));
                jr.push_back(std::move(ro));
            }
            o.set("ribbon_points", std::move(jr));
            jem.push_back(std::move(o));
        }
        jps.set("emitters", std::move(jem));
        JsonValue jeb = JsonValue::make_array();
        for (const auto& eb : ps.pre_sync_entity_bursts) {
            JsonValue o = JsonValue::make_object();
            o.set("entity_id", eb.entity_id.is_valid() ? eb.entity_id.to_string() : std::string{});
            o.set("burst", burst_to_json(eb.burst));
            jeb.push_back(std::move(o));
        }
        jps.set("pre_sync_entity_bursts", std::move(jeb));
        JsonValue jnb = JsonValue::make_array();
        for (const auto& nb : ps.pre_sync_name_bursts) {
            JsonValue o = JsonValue::make_object();
            o.set("entity_name", nb.entity_name);
            o.set("burst", burst_to_json(nb.burst));
            jnb.push_back(std::move(o));
        }
        jps.set("pre_sync_name_bursts", std::move(jnb));
        if (!ps.vfx_graphs.empty()) {
            JsonValue jvgs = JsonValue::make_array();
            for (const auto& vg : ps.vfx_graphs) {
                JsonValue o = JsonValue::make_object();
                o.set("entity_id", vg.entity_id.is_valid() ? vg.entity_id.to_string() : std::string{});
                o.set("entity_name", vg.entity_name);
                o.set("source_uri", vg.source_uri);
                o.set("asset_json", vg.asset_json);
                o.set("origin_pos", f3_to_json(vg.origin_pos));
                o.set("origin_rot", quat_to_json(vg.origin_rot));
                o.set("elapsed_sec", static_cast<double>(canonical_f32(vg.elapsed_sec)));
                o.set("reload_generation", static_cast<uint64_t>(vg.reload_generation));
                o.set("failed_reload_count", static_cast<uint64_t>(vg.failed_reload_count));
                o.set("last_reload_error", vg.last_reload_error);
                o.set("initialized", vg.initialized);
                JsonValue jst = JsonValue::make_array();
                for (const auto& st : vg.stages) {
                    JsonValue so = JsonValue::make_object();
                    JsonValue jov = JsonValue::make_object();
                    jov.set("has_spawn_rate_scale", st.live_override.has_spawn_rate_scale);
                    jov.set("spawn_rate_scale", static_cast<double>(canonical_f32(st.live_override.spawn_rate_scale)));
                    jov.set("has_curl_strength", st.live_override.has_curl_strength);
                    jov.set("curl_strength", static_cast<double>(canonical_f32(st.live_override.curl_strength)));
                    jov.set("has_soft_fade_dist", st.live_override.has_soft_fade_dist);
                    jov.set("soft_fade_dist", static_cast<double>(canonical_f32(st.live_override.soft_fade_dist)));
                    jov.set("has_sub_emitters_enabled", st.live_override.has_sub_emitters_enabled);
                    jov.set("sub_emitters_enabled", st.live_override.sub_emitters_enabled);
                    so.set("live_override", std::move(jov));
                    so.set("ring_cursor", static_cast<uint64_t>(st.ring_cursor));
                    so.set("tick_index", static_cast<uint64_t>(st.tick_index));
                    so.set("elapsed_sec", static_cast<double>(canonical_f32(st.elapsed_sec)));
                    so.set("spawn_accum", static_cast<double>(canonical_f32(st.spawn_accum)));
                    so.set("uv_scroll_offset", static_cast<double>(canonical_f32(st.uv_scroll_offset)));
                    so.set("total_spawned", st.total_spawned);
                    so.set("collision_count", st.collision_count);
                    so.set("sub_emit_count", st.sub_emit_count);
                    so.set("alive_count", static_cast<uint64_t>(st.alive_count));
                    so.set("fired_burst_mask", static_cast<uint64_t>(st.fired_burst_mask));
                    so.set("texture_bindless_id", static_cast<uint64_t>(st.texture_bindless_id));
                    so.set("mesh_asset_id", st.mesh_asset_id);
                    JsonValue jp = JsonValue::make_array();
                    for (const auto& p : st.particles) {
                        JsonValue po = JsonValue::make_object();
                        po.set("pos_age", f4_to_json(p.pos_age));
                        po.set("vel_lifetime", f4_to_json(p.vel_lifetime));
                        po.set("color", f4_to_json(p.color));
                        po.set("size_rot_ang_flags", f4_to_json(p.size_rot_ang_flags));
                        jp.push_back(std::move(po));
                    }
                    so.set("particles", std::move(jp));
                    JsonValue jd = JsonValue::make_array();
                    for (uint32_t d : st.particle_depths) jd.push_back(static_cast<uint64_t>(d));
                    so.set("particle_depths", std::move(jd));
                    JsonValue jm = JsonValue::make_array();
                    for (const auto& ms : st.mesh_states) {
                        JsonValue mo = JsonValue::make_object();
                        mo.set("rotation", quat_to_json(ms.rotation));
                        mo.set("angular_vel", f3_to_json(ms.angular_vel));
                        mo.set("scale", static_cast<double>(canonical_f32(ms.scale)));
                        jm.push_back(std::move(mo));
                    }
                    so.set("mesh_states", std::move(jm));
                    JsonValue jpb = JsonValue::make_array();
                    for (const auto& pb : st.pending_bursts) {
                        JsonValue pbo = JsonValue::make_object();
                        pbo.set("count", static_cast<uint64_t>(pb.count));
                        pbo.set("depth", static_cast<uint64_t>(pb.depth));
                        pbo.set("has_override_pos", pb.has_override_pos);
                        pbo.set("override_pos", f3_to_json(pb.override_pos));
                        pbo.set("has_inherited_vel", pb.has_inherited_vel);
                        pbo.set("inherited_vel", f3_to_json(pb.inherited_vel));
                        pbo.set("speed_scale", static_cast<double>(canonical_f32(pb.speed_scale)));
                        jpb.push_back(std::move(pbo));
                    }
                    so.set("pending_bursts", std::move(jpb));
                    JsonValue jrp = JsonValue::make_array();
                    for (const auto& rp : st.ribbon_points) {
                        JsonValue rpo = JsonValue::make_object();
                        rpo.set("position", f3_to_json(rp.position));
                        rpo.set("age", static_cast<double>(canonical_f32(rp.age)));
                        rpo.set("max_age", static_cast<double>(canonical_f32(rp.max_age)));
                        jrp.push_back(std::move(rpo));
                    }
                    so.set("ribbon_points", std::move(jrp));
                    jst.push_back(std::move(so));
                }
                o.set("stages", std::move(jst));
                jvgs.push_back(std::move(o));
            }
            jps.set("vfx_graphs", std::move(jvgs));
        }
        root.set("particles", std::move(jps));
    }
    if (data.crowd) {
        const auto& cr = *data.crowd;
        JsonValue jcr = JsonValue::make_object();
        jcr.set("max_agents", cr.max_agents);
        JsonValue jag = JsonValue::make_array();
        for (const auto& ag : cr.agents) {
            JsonValue o = JsonValue::make_object();
            o.set("handle", ag.handle);
            o.set("entity_id", ag.entity_id.is_valid() ? ag.entity_id.to_string() : std::string{});
            o.set("entity_name", ag.entity_name);
            o.set("radius", static_cast<double>(canonical_f32(ag.radius)));
            o.set("height", static_cast<double>(canonical_f32(ag.height)));
            o.set("max_speed", static_cast<double>(canonical_f32(ag.max_speed)));
            o.set("max_acceleration", static_cast<double>(canonical_f32(ag.max_acceleration)));
            o.set("avoidance_horizon", static_cast<double>(canonical_f32(ag.avoidance_horizon)));
            o.set("separation_weight", static_cast<double>(canonical_f32(ag.separation_weight)));
            o.set("arrival_tolerance", static_cast<double>(canonical_f32(ag.arrival_tolerance)));
            o.set("auto_replan", ag.auto_replan);
            o.set("include_flags", ag.include_flags);
            o.set("exclude_flags", ag.exclude_flags);
            o.set("search_extents", f3_to_json(ag.search_extents));
            o.set("allow_off_mesh_links", ag.allow_off_mesh_links);
            o.set("allow_partial_path", ag.allow_partial_path);
            o.set("max_nodes_expanded", ag.max_nodes_expanded);
            o.set("state", static_cast<uint32_t>(ag.state));
            o.set("position", f3_to_json(ag.position));
            o.set("velocity", f3_to_json(ag.velocity));
            o.set("desired_velocity", f3_to_json(ag.desired_velocity));
            o.set("target", f3_to_json(ag.target));
            o.set("has_target", ag.has_target);
            o.set("current_poly", u64_to_json(ag.current_poly));
            JsonValue jwp = JsonValue::make_array();
            for (const auto& wp : ag.waypoints) {
                JsonValue wo = JsonValue::make_object();
                wo.set("position", f3_to_json(wp.position));
                wo.set("poly_ref", u64_to_json(wp.poly_ref));
                wo.set("off_mesh_flags", static_cast<uint64_t>(wp.off_mesh_flags));
                jwp.push_back(std::move(wo));
            }
            o.set("waypoints", std::move(jwp));
            JsonValue jpc = JsonValue::make_array();
            for (uint64_t pr : ag.poly_corridor) jpc.push_back(u64_to_json(pr));
            o.set("poly_corridor", std::move(jpc));
            o.set("path_total_length", static_cast<double>(canonical_f32(ag.path_total_length)));
            o.set("path_partial", ag.path_partial);
            o.set("path_valid", ag.path_valid);
            o.set("waypoint_index", ag.waypoint_index);
            o.set("last_nav_version", u64_to_json(ag.last_nav_version));
            o.set("replan_count", ag.replan_count);
            jag.push_back(std::move(o));
        }
        jcr.set("agents", std::move(jag));
        root.set("crowd", std::move(jcr));
    }
    if (data.input_buffer) {
        const auto& ib = *data.input_buffer;
        JsonValue jib = JsonValue::make_object();
        jib.set("buffer_window_sec", static_cast<double>(canonical_f32(ib.buffer_window_sec)));
        jib.set("held_actions", ib.held_actions);
        jib.set("pending_pressed", ib.pending_pressed);
        jib.set("pending_released", ib.pending_released);
        jib.set("step_just_pressed", ib.step_just_pressed);
        jib.set("step_just_released", ib.step_just_released);
        jib.set("buffered_press_active", ib.buffered_press_active);
        JsonValue jttl = JsonValue::make_array();
        for (float t : ib.buffered_press_ttl) jttl.push_back(static_cast<double>(canonical_f32(t)));
        jib.set("buffered_press_ttl", std::move(jttl));
        JsonValue jax = JsonValue::make_array();
        for (float a : ib.axes) jax.push_back(static_cast<double>(canonical_f32(a)));
        jib.set("axes", std::move(jax));
        jib.set("mouse_pos", f2_to_json(ib.mouse_pos));
        jib.set("held_mouse", static_cast<uint32_t>(ib.held_mouse));
        jib.set("pending_mouse_pressed", static_cast<uint32_t>(ib.pending_mouse_pressed));
        jib.set("pending_mouse_released", static_cast<uint32_t>(ib.pending_mouse_released));
        jib.set("step_mouse_pressed", static_cast<uint32_t>(ib.step_mouse_pressed));
        jib.set("step_mouse_released", static_cast<uint32_t>(ib.step_mouse_released));
        auto u16_arr = [](const std::vector<uint16_t>& v) {
            JsonValue a = JsonValue::make_array();
            for (uint16_t x : v) a.push_back(static_cast<uint32_t>(x));
            return a;
        };
        jib.set("held_keys", u16_arr(ib.held_keys));
        jib.set("pending_key_pressed", u16_arr(ib.pending_key_pressed));
        jib.set("pending_key_released", u16_arr(ib.pending_key_released));
        jib.set("step_key_pressed", u16_arr(ib.step_key_pressed));
        jib.set("step_key_released", u16_arr(ib.step_key_released));
        jib.set("key_mods", static_cast<uint32_t>(ib.key_mods));
        jib.set("pending_text_input", ib.pending_text_input);
        jib.set("step_text_input", ib.step_text_input);
        root.set("input_buffer", std::move(jib));
    }
    if (!data.ai_pending_sounds.empty()) {
        JsonValue jsnd = JsonValue::make_array();
        for (const auto& s : data.ai_pending_sounds) {
            JsonValue o = JsonValue::make_object();
            o.set("position", f3_to_json(s.position));
            o.set("loudness", static_cast<double>(canonical_f32(s.loudness)));
            o.set("source_id", s.source_id.is_valid() ? s.source_id.to_string() : std::string{});
            o.set("tag", s.tag);
            o.set("team_id", s.team_id);
            jsnd.push_back(std::move(o));
        }
        root.set("ai_pending_sounds", std::move(jsnd));
    }
    if (!data.script_pending_events.empty()) {
        JsonValue jev = JsonValue::make_array();
        for (const auto& ev : data.script_pending_events) {
            JsonValue o = JsonValue::make_object();
            o.set("event_name", ev.event_name);
            o.set("source_id", ev.source_id.is_valid() ? ev.source_id.to_string() : std::string{});
            o.set("float_arg", static_cast<double>(canonical_f32(ev.float_arg)));
            o.set("string_arg", ev.string_arg);
            jev.push_back(std::move(o));
        }
        root.set("script_pending_events", std::move(jev));
    }
    if (!data.plugin_states.empty()) {
        JsonValue jpl = JsonValue::make_array();
        for (const auto& ps : data.plugin_states) {
            JsonValue o = JsonValue::make_object();
            o.set("plugin_name", ps.plugin_name);
            o.set("data_hex", bytes_to_hex(ps.data));
            jpl.push_back(std::move(o));
        }
        root.set("plugin_states", std::move(jpl));
    }
    if (has_destruction_env_extension(data)) {
        const SaveDestructionEnvState& de = *data.destruction_env;
        JsonValue jde = JsonValue::make_object();
        jde.set("max_active_debris", static_cast<uint64_t>(de.max_active_debris));
        jde.set("debris_lifetime_sec", static_cast<double>(canonical_f32(de.debris_lifetime_sec)));
        jde.set("next_event_id", u64_to_json(de.next_event_id));
        jde.set("next_debris_id", u64_to_json(de.next_debris_id));

        JsonValue jds = JsonValue::make_array();
        for (const auto& d : de.destructibles) {
            JsonValue o = JsonValue::make_object();
            o.set("source_entity_id", d.source_entity_id.is_valid() ? d.source_entity_id.to_string() : std::string{});
            o.set("anchor_pos", f3_to_json(d.anchor_pos));
            o.set("anchor_rot", quat_to_json(d.anchor_rot));
            o.set("health", static_cast<double>(canonical_f32(d.health)));
            o.set("max_health", static_cast<double>(canonical_f32(d.max_health)));
            o.set("fracture_threshold", static_cast<double>(canonical_f32(d.fracture_threshold)));
            o.set("blast_impulse_scale", static_cast<double>(canonical_f32(d.blast_impulse_scale)));
            o.set("total_mass", static_cast<double>(canonical_f32(d.total_mass)));
            o.set("breach_fraction", static_cast<double>(canonical_f32(d.breach_fraction)));
            o.set("material_tag", static_cast<uint64_t>(d.material_tag));
            o.set("net_id", static_cast<uint64_t>(d.net_id));
            o.set("debris_mesh_asset_id", u64_to_json(d.debris_mesh_asset_id));
            o.set("debris_color", f4_to_json(d.debris_color));
            o.set("debris_metallic", static_cast<double>(canonical_f32(d.debris_metallic)));
            o.set("debris_roughness", static_cast<double>(canonical_f32(d.debris_roughness)));
            o.set("debris_collision_layer", static_cast<uint64_t>(d.debris_collision_layer));
            o.set("debris_collision_mask", static_cast<uint64_t>(d.debris_collision_mask));
            o.set("nav_obstacle_handle", static_cast<uint64_t>(d.nav_obstacle_handle));
            o.set("nav_bounds_min", f3_to_json(d.nav_bounds_min));
            o.set("nav_bounds_max", f3_to_json(d.nav_bounds_max));
            o.set("nav_breached", d.nav_breached);
            o.set("intact_mesh_hidden", d.intact_mesh_hidden);
            o.set("pattern_half_extents", f3_to_json(d.pattern_half_extents));
            o.set("pattern_seed", u64_to_json(d.pattern_seed));
            o.set("pattern_anchor_bottom", d.pattern_anchor_bottom);
            o.set("chunk_count", static_cast<uint64_t>(d.chunk_count));
            JsonValue jch = JsonValue::make_array();
            for (float ch : d.chunk_health) jch.push_back(static_cast<double>(canonical_f32(ch)));
            o.set("chunk_health", std::move(jch));
            JsonValue jbr = JsonValue::make_array();
            for (uint8_t br : d.chunk_broken) jbr.push_back(static_cast<uint64_t>(br ? 1u : 0u));
            o.set("chunk_broken", std::move(jbr));
            JsonValue jpx = JsonValue::make_array();
            for (const EntityId& pid : d.intact_chunk_entity_ids) {
                jpx.push_back(pid.is_valid() ? pid.to_string() : std::string{});
            }
            o.set("intact_chunk_entity_ids", std::move(jpx));
            jds.push_back(std::move(o));
        }
        jde.set("destructibles", std::move(jds));

        JsonValue jdp = JsonValue::make_array();
        for (const auto& dp : de.debris_pool) {
            JsonValue o = JsonValue::make_object();
            o.set("debris_id", u64_to_json(dp.debris_id));
            o.set("debris_entity_id", dp.debris_entity_id.is_valid() ? dp.debris_entity_id.to_string() : std::string{});
            o.set("source_entity_id", dp.source_entity_id.is_valid() ? dp.source_entity_id.to_string() : std::string{});
            o.set("chunk_index", static_cast<uint64_t>(dp.chunk_index));
            o.set("age_sec", static_cast<double>(canonical_f32(dp.age_sec)));
            o.set("lifetime_sec", static_cast<double>(canonical_f32(dp.lifetime_sec)));
            o.set("half_extents", f3_to_json(dp.half_extents));
            o.set("material_tag", static_cast<uint64_t>(dp.material_tag));
            jdp.push_back(std::move(o));
        }
        jde.set("debris_pool", std::move(jdp));

        jde.set("max_foliage_bends", static_cast<uint64_t>(de.max_foliage_bends));
        jde.set("max_surface_ripples", static_cast<uint64_t>(de.max_surface_ripples));
        jde.set("next_bend_id", static_cast<uint64_t>(de.next_bend_id));
        jde.set("next_ripple_id", static_cast<uint64_t>(de.next_ripple_id));
        jde.set("water_surface_y", static_cast<double>(canonical_f32(de.water_surface_y)));

        JsonValue jfb = JsonValue::make_array();
        for (const auto& fb : de.foliage_bends) {
            JsonValue o = JsonValue::make_object();
            o.set("pos", f3_to_json(fb.pos));
            o.set("dir", f3_to_json(fb.dir));
            o.set("radius", static_cast<double>(canonical_f32(fb.radius)));
            o.set("strength", static_cast<double>(canonical_f32(fb.strength)));
            o.set("decay_rate", static_cast<double>(canonical_f32(fb.decay_rate)));
            o.set("age_sec", static_cast<double>(canonical_f32(fb.age_sec)));
            o.set("stamp_id", static_cast<uint64_t>(fb.stamp_id));
            jfb.push_back(std::move(o));
        }
        jde.set("foliage_bends", std::move(jfb));

        JsonValue jsr = JsonValue::make_array();
        for (const auto& sr : de.surface_ripples) {
            JsonValue o = JsonValue::make_object();
            o.set("origin", f3_to_json(sr.origin));
            o.set("radius", static_cast<double>(canonical_f32(sr.radius)));
            o.set("max_radius", static_cast<double>(canonical_f32(sr.max_radius)));
            o.set("speed", static_cast<double>(canonical_f32(sr.speed)));
            o.set("wavelength", static_cast<double>(canonical_f32(sr.wavelength)));
            o.set("amplitude", static_cast<double>(canonical_f32(sr.amplitude)));
            o.set("decay", static_cast<double>(canonical_f32(sr.decay)));
            o.set("age_sec", static_cast<double>(canonical_f32(sr.age_sec)));
            o.set("ripple_id", static_cast<uint64_t>(sr.ripple_id));
            jsr.push_back(std::move(o));
        }
        jde.set("surface_ripples", std::move(jsr));
        root.set("destruction_env", std::move(jde));
    }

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
        if (const JsonValue* sv = jseq->find("schema_version")) {
            if (!json_to_u32(sv, sq.schema_version)) return fail("Invalid active_sequence schema_version in JSON save");
        }
        if (const JsonValue* hp = jseq->find("has_cinematic_post")) {
            if (!json_to_bool(hp, sq.has_cinematic_post)) return fail("Invalid active_sequence has_cinematic_post in JSON save");
        }
        if (const JsonValue* v = jseq->find("post_exposure"); v && !json_to_f32(v, sq.post_exposure)) return fail("Invalid active_sequence post_exposure in JSON save");
        if (const JsonValue* v = jseq->find("post_dof_focus_dist"); v && !json_to_f32(v, sq.post_dof_focus_dist)) return fail("Invalid active_sequence post_dof_focus_dist in JSON save");
        if (const JsonValue* v = jseq->find("post_dof_aperture"); v && !json_to_f32(v, sq.post_dof_aperture)) return fail("Invalid active_sequence post_dof_aperture in JSON save");
        if (const JsonValue* v = jseq->find("post_dof_focal_length"); v && !json_to_f32(v, sq.post_dof_focal_length)) return fail("Invalid active_sequence post_dof_focal_length in JSON save");
        if (const JsonValue* v = jseq->find("post_bloom_intensity"); v && !json_to_f32(v, sq.post_bloom_intensity)) return fail("Invalid active_sequence post_bloom_intensity in JSON save");
        if (const JsonValue* v = jseq->find("post_letterbox_aspect"); v && !json_to_f32(v, sq.post_letterbox_aspect)) return fail("Invalid active_sequence post_letterbox_aspect in JSON save");
        if (const JsonValue* jf = jseq->find("post_fade_rgba")) {
            if (!jf->is_array() || jf->array_val.size() != 4u ||
                !json_to_f32(&jf->array_val[0], sq.post_fade_rgba.x) ||
                !json_to_f32(&jf->array_val[1], sq.post_fade_rgba.y) ||
                !json_to_f32(&jf->array_val[2], sq.post_fade_rgba.z) ||
                !json_to_f32(&jf->array_val[3], sq.post_fade_rgba.w)) {
                return fail("Invalid active_sequence post_fade_rgba in JSON save");
            }
        }
        if (const JsonValue* jsubs = jseq->find("active_subtitles")) {
            if (!jsubs->is_array() || jsubs->array_val.size() > kMaxSaveSequenceSubtitles) {
                return fail("Invalid active_sequence active_subtitles in JSON save");
            }
            sq.active_subtitles.reserve(jsubs->array_val.size());
            for (const JsonValue& js : jsubs->array_val) {
                if (!js.is_object()) return fail("Invalid active_subtitle entry in JSON save");
                SaveSequenceSubtitle sub{};
                const JsonValue* jc = js.find("color");
                if (!json_to_f32(js.find("start_sec"), sub.start_sec) ||
                    !json_to_f32(js.find("end_sec"), sub.end_sec) ||
                    !json_to_str(js.find("speaker"), sub.speaker) ||
                    !json_to_str(js.find("text"), sub.text) ||
                    !jc || !jc->is_array() || jc->array_val.size() != 4u ||
                    !json_to_f32(&jc->array_val[0], sub.color.x) ||
                    !json_to_f32(&jc->array_val[1], sub.color.y) ||
                    !json_to_f32(&jc->array_val[2], sub.color.z) ||
                    !json_to_f32(&jc->array_val[3], sub.color.w)) {
                    return fail("Invalid active_subtitle fields in JSON save");
                }
                sq.active_subtitles.push_back(std::move(sub));
            }
        }
        if (const JsonValue* jmps = jseq->find("active_material_params")) {
            if (!jmps->is_array() || jmps->array_val.size() > kMaxSaveSequenceParams) {
                return fail("Invalid active_sequence active_material_params in JSON save");
            }
            sq.active_material_params.reserve(jmps->array_val.size());
            for (const JsonValue& jm : jmps->array_val) {
                if (!jm.is_object()) return fail("Invalid active_material_param entry in JSON save");
                SaveSequenceMaterialParam mp{};
                uint32_t vk = 0u;
                const JsonValue* jv = jm.find("value");
                if (!json_to_str(jm.find("target_entity"), mp.target_entity) ||
                    !json_to_str(jm.find("param_name"), mp.param_name) ||
                    !json_to_u32(jm.find("value_kind"), vk) || (vk != 0u && vk != 2u && vk != 3u) ||
                    !jv || !jv->is_array() || jv->array_val.size() != 4u ||
                    !json_to_f32(&jv->array_val[0], mp.value.x) ||
                    !json_to_f32(&jv->array_val[1], mp.value.y) ||
                    !json_to_f32(&jv->array_val[2], mp.value.z) ||
                    !json_to_f32(&jv->array_val[3], mp.value.w)) {
                    return fail("Invalid active_material_param fields in JSON save");
                }
                mp.value_kind = static_cast<uint8_t>(vk);
                sq.active_material_params.push_back(std::move(mp));
            }
        }
        if (const JsonValue* jabs = jseq->find("active_anim_blends")) {
            if (!jabs->is_array() || jabs->array_val.size() > kMaxSaveSequenceAnimBlends) {
                return fail("Invalid active_sequence active_anim_blends in JSON save");
            }
            sq.active_anim_blends.reserve(jabs->array_val.size());
            for (const JsonValue& ja : jabs->array_val) {
                if (!ja.is_object()) return fail("Invalid active_anim_blend entry in JSON save");
                SaveSequenceAnimBlend ab{};
                if (!json_to_str(ja.find("target_entity"), ab.target_entity) ||
                    !json_to_u32(ja.find("clip_index"), ab.clip_index) ||
                    !json_to_bool(ja.find("has_clip"), ab.has_clip) ||
                    !json_to_f32(ja.find("clip_time_sec"), ab.clip_time_sec) ||
                    !json_to_u32(ja.find("layer_index"), ab.layer_index) ||
                    !json_to_f32(ja.find("layer_weight"), ab.layer_weight) ||
                    !json_to_str(ja.find("param_name"), ab.param_name) ||
                    !json_to_f32(ja.find("param_value"), ab.param_value) ||
                    !json_to_bool(ja.find("has_param"), ab.has_param) ||
                    !json_to_u32(ja.find("morph_index"), ab.morph_index) ||
                    !json_to_f32(ja.find("morph_weight"), ab.morph_weight) ||
                    !json_to_bool(ja.find("has_morph"), ab.has_morph)) {
                    return fail("Invalid active_anim_blend fields in JSON save");
                }
                sq.active_anim_blends.push_back(std::move(ab));
            }
        }
        out.meta.active_sequence = std::move(sq);
    }
    if (const JsonValue* v = jmeta->find("prefab_spawn_seq")) {
        if (!json_to_u64(v, out.meta.prefab_spawn_seq)) return fail("Invalid prefab_spawn_seq in JSON save");
    }
    if (const JsonValue* v = jmeta->find("physics_rng_state")) {
        if (!json_to_u64(v, out.meta.physics_rng_state)) return fail("Invalid physics_rng_state in JSON save");
    }
    if (const JsonValue* v = jmeta->find("ai_rng_state")) {
        if (!json_to_u64(v, out.meta.ai_rng_state)) return fail("Invalid ai_rng_state in JSON save");
    }
    if (const JsonValue* v = jmeta->find("script_rng_state")) {
        if (!json_to_u64(v, out.meta.script_rng_state)) return fail("Invalid script_rng_state in JSON save");
    }
    if (const JsonValue* jwo = jmeta->find("world_origin")) {
        if (!jwo->is_object()) return fail("Invalid world_origin object in JSON save");
        SaveWorldOriginState wo{};
        const JsonValue* jorig = jwo->find("origin_world_m");
        const JsonValue* jsec = jwo->find("sector");
        const JsonValue* jdelta = jwo->find("rebase_delta_world_m");
        if (!jorig || !jorig->is_array() || jorig->array_val.size() != 3u ||
            !json_to_f64(&jorig->array_val[0], wo.origin_x) ||
            !json_to_f64(&jorig->array_val[1], wo.origin_y) ||
            !json_to_f64(&jorig->array_val[2], wo.origin_z) ||
            !jsec || !jsec->is_array() || jsec->array_val.size() != 3u ||
            !json_to_i64(&jsec->array_val[0], wo.sector_x) ||
            !json_to_i64(&jsec->array_val[1], wo.sector_y) ||
            !json_to_i64(&jsec->array_val[2], wo.sector_z) ||
            !json_to_f64(jwo->find("sector_size_m"), wo.sector_size_m) ||
            !json_to_f64(jwo->find("rebase_threshold_m"), wo.rebase_threshold_m) ||
            !json_to_u64(jwo->find("rebase_count"), wo.rebase_count) ||
            !jdelta || !jdelta->is_array() || jdelta->array_val.size() != 3u ||
            !json_to_f64(&jdelta->array_val[0], wo.rebase_delta_x) ||
            !json_to_f64(&jdelta->array_val[1], wo.rebase_delta_y) ||
            !json_to_f64(&jdelta->array_val[2], wo.rebase_delta_z) ||
            !json_to_bool(jwo->find("rebase_y"), wo.rebase_y) ||
            !json_to_bool(jwo->find("auto_rebase_enabled"), wo.auto_rebase_enabled)) {
            return fail("Invalid world_origin fields in JSON save");
        }
        out.meta.world_origin = wo;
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
            if (const JsonValue* v = jcc->find("has_extended_cc_state")) {
                if (!json_to_bool(v, cc.has_extended_cc_state)) return fail("Invalid JSON CC has_extended_cc_state");
            }
            if (cc.has_extended_cc_state) {
                if (!json_to_f32(jcc->find("controller_vy"), cc.controller_vy) ||
                    !json_to_f32(jcc->find("yaw"), cc.yaw) ||
                    !json_to_entity_id(jcc->find("ground_entity_id"), cc.ground_entity_id, true) ||
                    !json_to_f3(jcc->find("last_ground_pos"), cc.last_ground_pos) ||
                    !json_to_quat(jcc->find("last_ground_rot"), cc.last_ground_rot) ||
                    !json_to_bool(jcc->find("has_last_ground_pose"), cc.has_last_ground_pose)) {
                    return fail("Invalid extended fields in JSON character_controller");
                }
                if (const JsonValue* jtr = jcc->find("prev_triggers")) {
                    if (!jtr->is_array() || jtr->array_val.size() > kMaxSavePhysicsPairs) {
                        return fail("Invalid JSON CC prev_triggers");
                    }
                    cc.prev_triggers.resize(jtr->array_val.size());
                    for (size_t i = 0u; i < jtr->array_val.size(); ++i) {
                        const JsonValue& to = jtr->array_val[i];
                        if (!to.is_object() ||
                            !json_to_entity_id(to.find("entity_id"), cc.prev_triggers[i].entity_id, true) ||
                            !json_to_f3(to.find("normal"), cc.prev_triggers[i].normal) ||
                            !json_to_f3(to.find("point"), cc.prev_triggers[i].point)) {
                            return fail("Invalid JSON CC prev_trigger entry");
                        }
                    }
                }
            }
            ent.character_controller = std::move(cc);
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
                    if (const JsonValue* jlsm = jl.find("state_machine")) {
                        SaveAnimSmState lsm{};
                        if (!json_to_anim_sm(jlsm, lsm)) return fail("Invalid JSON AnimLayer state_machine");
                        lyr.state_machine = std::move(lsm);
                    }
                    sk.layers.push_back(std::move(lyr));
                }
            }
            if (const JsonValue* jag = jsk->find("anim_graph")) {
                if (!jag->is_object()) return fail("Invalid JSON anim_graph");
                SaveAnimGraphState ag{};
                if (!json_to_u32(jag->find("current_state"), ag.current_state) ||
                    !json_to_u32(jag->find("next_state"), ag.next_state) ||
                    !json_to_bool(jag->find("in_transition"), ag.in_transition) ||
                    !json_to_f64(jag->find("current_time_sec"), ag.current_time_sec) ||
                    !json_to_f64(jag->find("current_phase"), ag.current_phase) ||
                    !json_to_f64(jag->find("next_time_sec"), ag.next_time_sec) ||
                    !json_to_f64(jag->find("next_phase"), ag.next_phase) ||
                    !json_to_f64(jag->find("transition_elapsed"), ag.transition_elapsed) ||
                    !json_to_f64(jag->find("transition_duration"), ag.transition_duration)) {
                    return fail("Invalid JSON anim_graph fields");
                }
                if (const JsonValue* jagl = jag->find("layers")) {
                    if (!jagl->is_array() || jagl->array_val.size() > kMaxSaveAnimLayers) return fail("Invalid JSON ag.layers");
                    ag.layers.resize(jagl->array_val.size());
                    for (size_t i = 0u; i < jagl->array_val.size(); ++i) {
                        const JsonValue& lo = jagl->array_val[i];
                        if (!lo.is_object() ||
                            !json_to_f64(lo.find("time_sec"), ag.layers[i].time_sec) ||
                            !json_to_f64(lo.find("phase"), ag.layers[i].phase) ||
                            !json_to_f32(lo.find("weight"), ag.layers[i].weight)) {
                            return fail("Invalid JSON ag.layer");
                        }
                    }
                }
                if (const JsonValue* jagp = jag->find("params")) {
                    if (!jagp->is_array() || jagp->array_val.size() > kMaxSaveAnimParams) return fail("Invalid JSON ag.params");
                    ag.params.resize(jagp->array_val.size());
                    for (size_t i = 0u; i < jagp->array_val.size(); ++i) {
                        const JsonValue& po = jagp->array_val[i];
                        if (!po.is_object() ||
                            !json_to_f32(po.find("float_val"), ag.params[i].float_val) ||
                            !json_to_i32(po.find("int_val"), ag.params[i].int_val) ||
                            !json_to_bool(po.find("bool_val"), ag.params[i].bool_val) ||
                            !json_to_bool(po.find("trigger_pending"), ag.params[i].trigger_pending)) {
                            return fail("Invalid JSON ag.param");
                        }
                    }
                }
                if (const JsonValue* jagtb = jag->find("two_bone_iks")) {
                    if (!jagtb->is_array() || jagtb->array_val.size() > kMaxSaveAnimIks) return fail("Invalid JSON ag.two_bone_iks");
                    ag.two_bone_iks.resize(jagtb->array_val.size());
                    for (size_t i = 0u; i < jagtb->array_val.size(); ++i) {
                        const JsonValue& io = jagtb->array_val[i];
                        if (!io.is_object() ||
                            !json_to_f3(io.find("target_pos"), ag.two_bone_iks[i].target_pos) ||
                            !json_to_f3(io.find("pole_target"), ag.two_bone_iks[i].pole_target) ||
                            !json_to_bool(io.find("has_pole_target"), ag.two_bone_iks[i].has_pole_target) ||
                            !json_to_f32(io.find("weight"), ag.two_bone_iks[i].weight)) {
                            return fail("Invalid JSON ag.two_bone_ik");
                        }
                    }
                }
                if (const JsonValue* jagfb = jag->find("fabrik_iks")) {
                    if (!jagfb->is_array() || jagfb->array_val.size() > kMaxSaveAnimIks) return fail("Invalid JSON ag.fabrik_iks");
                    ag.fabrik_iks.resize(jagfb->array_val.size());
                    for (size_t i = 0u; i < jagfb->array_val.size(); ++i) {
                        const JsonValue& io = jagfb->array_val[i];
                        if (!io.is_object() ||
                            !json_to_f3(io.find("target_pos"), ag.fabrik_iks[i].target_pos) ||
                            !json_to_f32(io.find("weight"), ag.fabrik_iks[i].weight)) {
                            return fail("Invalid JSON ag.fabrik_ik");
                        }
                    }
                }
                sk.anim_graph = std::move(ag);
            }
            if (const JsonValue* jsm = jsk->find("state_machine")) {
                SaveAnimSmState sm{};
                if (!json_to_anim_sm(jsm, sm)) return fail("Invalid JSON skinned_mesh.state_machine");
                sk.state_machine = std::move(sm);
            }
            if (const JsonValue* v = jsk->find("use_state_machine")) {
                if (!json_to_bool(v, sk.use_state_machine)) return fail("Invalid JSON use_state_machine");
            }
            if (const JsonValue* jmw = jsk->find("morph_weights")) {
                if (!jmw->is_array() || jmw->array_val.size() > kMaxSaveMorphTargets) return fail("Invalid JSON morph_weights");
                sk.morph_weights.resize(jmw->array_val.size());
                for (size_t i = 0u; i < jmw->array_val.size(); ++i) {
                    if (!json_to_f32(&jmw->array_val[i], sk.morph_weights[i])) return fail("Invalid JSON morph_weight");
                }
            }
            if (const JsonValue* jmo = jsk->find("morph_overrides")) {
                if (!jmo->is_array() || jmo->array_val.size() > kMaxSaveMorphTargets) return fail("Invalid JSON morph_overrides");
                sk.morph_overrides.resize(jmo->array_val.size());
                for (size_t i = 0u; i < jmo->array_val.size(); ++i) {
                    const JsonValue& o = jmo->array_val[i];
                    if (!o.is_object() ||
                        !json_to_u32(o.find("target_index"), sk.morph_overrides[i].target_index) ||
                        !json_to_f32(o.find("weight"), sk.morph_overrides[i].weight)) {
                        return fail("Invalid JSON morph_override");
                    }
                }
            }
            if (const JsonValue* v = jsk->find("has_root_motion_state")) {
                if (!json_to_bool(v, sk.has_root_motion_state)) return fail("Invalid JSON has_root_motion_state");
            }
            if (sk.has_root_motion_state) {
                if (!json_to_f3(jsk->find("last_root_motion_pos"), sk.last_root_motion_pos) ||
                    !json_to_quat(jsk->find("last_root_motion_rot"), sk.last_root_motion_rot) ||
                    !json_to_f3(jsk->find("pending_root_motion_pos"), sk.pending_root_motion_pos) ||
                    !json_to_quat(jsk->find("pending_root_motion_rot"), sk.pending_root_motion_rot)) {
                    return fail("Invalid JSON root_motion_state");
                }
            }
            if (const JsonValue* jtb = jsk->find("two_bone_iks")) {
                if (!jtb->is_array() || jtb->array_val.size() > kMaxSaveAnimIks) return fail("Invalid JSON two_bone_iks");
                sk.two_bone_iks.resize(jtb->array_val.size());
                for (size_t i = 0u; i < jtb->array_val.size(); ++i) {
                    const JsonValue& o = jtb->array_val[i];
                    auto& ik = sk.two_bone_iks[i];
                    if (!o.is_object() ||
                        !json_to_u32(o.find("root_joint"), ik.root_joint) ||
                        !json_to_u32(o.find("mid_joint"), ik.mid_joint) ||
                        !json_to_u32(o.find("end_joint"), ik.end_joint) ||
                        !json_to_f3(o.find("target_pos"), ik.target_pos) ||
                        !json_to_f3(o.find("pole_target"), ik.pole_target) ||
                        !json_to_bool(o.find("use_pole_target"), ik.use_pole_target) ||
                        !json_to_f32(o.find("weight"), ik.weight) ||
                        !json_to_f32(o.find("max_extension_ratio"), ik.max_extension_ratio)) {
                        return fail("Invalid JSON entity two_bone_ik");
                    }
                }
            }
            if (const JsonValue* jfb = jsk->find("fabrik_iks")) {
                if (!jfb->is_array() || jfb->array_val.size() > kMaxSaveAnimIks) return fail("Invalid JSON fabrik_iks");
                sk.fabrik_iks.resize(jfb->array_val.size());
                for (size_t i = 0u; i < jfb->array_val.size(); ++i) {
                    const JsonValue& o = jfb->array_val[i];
                    auto& ik = sk.fabrik_iks[i];
                    const JsonValue* jc = o.find("chain_joints");
                    const JsonValue* jca = o.find("max_cone_angles_deg");
                    if (!o.is_object() || !jc || !jc->is_array() || jc->array_val.size() > 1024u ||
                        !jca || !jca->is_array() || jca->array_val.size() > 1024u ||
                        !json_to_f3(o.find("target_pos"), ik.target_pos) ||
                        !json_to_f32(o.find("tolerance"), ik.tolerance) ||
                        !json_to_u32(o.find("max_iterations"), ik.max_iterations) ||
                        !json_to_f32(o.find("weight"), ik.weight) ||
                        !json_to_f32(o.find("default_max_cone_angle_deg"), ik.default_max_cone_angle_deg)) {
                        return fail("Invalid JSON entity fabrik_ik");
                    }
                    ik.chain_joints.resize(jc->array_val.size());
                    for (size_t ji = 0u; ji < jc->array_val.size(); ++ji) {
                        if (!json_to_u32(&jc->array_val[ji], ik.chain_joints[ji])) return fail("Invalid JSON fabrik joint");
                    }
                    ik.max_cone_angles_deg.resize(jca->array_val.size());
                    for (size_t ci = 0u; ci < jca->array_val.size(); ++ci) {
                        if (!json_to_f32(&jca->array_val[ci], ik.max_cone_angles_deg[ci])) return fail("Invalid JSON fabrik cone");
                    }
                }
            }
            if (const JsonValue* jadv = jsk->find("advanced_anim")) {
                SaveAdvancedAnimState adv{};
                if (!json_to_adv_anim(jadv, adv)) return fail("Invalid JSON advanced_anim");
                sk.advanced_anim = std::move(adv);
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
            if (const JsonValue* v = jau->find("has_extended_audio_state")) {
                if (!json_to_bool(v, au.has_extended_audio_state)) return fail("Invalid JSON has_extended_audio_state");
            }
            if (au.has_extended_audio_state) {
                if (!json_to_f64(jau->find("playhead_frame"), au.playhead_frame) ||
                    !json_to_bool(jau->find("logical_active"), au.logical_active)) {
                    return fail("Invalid extended fields in JSON audio_source");
                }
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
            if (const JsonValue* v = jsc->find("has_extended_vm_state")) {
                if (!json_to_bool(v, sc.has_extended_vm_state)) return fail("Invalid JSON has_extended_vm_state");
            }
            if (sc.has_extended_vm_state) {
                if (const JsonValue* jer = jsc->find("vm_entity_regs")) {
                    if (!jer->is_array() || jer->array_val.size() > kMaxSaveVmRegs) return fail("Invalid JSON vm_entity_regs");
                    sc.vm_entity_regs.resize(jer->array_val.size());
                    for (size_t i = 0u; i < jer->array_val.size(); ++i) {
                        if (!json_to_entity_id(&jer->array_val[i], sc.vm_entity_regs[i], true)) return fail("Invalid JSON vm_entity_reg");
                    }
                }
                if (const JsonValue* jsr = jsc->find("vm_string_regs")) {
                    if (!jsr->is_array() || jsr->array_val.size() > kMaxSaveVmRegs) return fail("Invalid JSON vm_string_regs");
                    sc.vm_string_regs.resize(jsr->array_val.size());
                    for (size_t i = 0u; i < jsr->array_val.size(); ++i) {
                        if (!json_to_u32(&jsr->array_val[i], sc.vm_string_regs[i])) return fail("Invalid JSON vm_string_reg");
                    }
                }
                if (const JsonValue* jds = jsc->find("vm_dynamic_strings")) {
                    if (!jds->is_array() || jds->array_val.size() > kMaxSaveVmStrings) return fail("Invalid JSON vm_dynamic_strings");
                    sc.vm_dynamic_strings.resize(jds->array_val.size());
                    for (size_t i = 0u; i < jds->array_val.size(); ++i) {
                        if (!json_to_str(&jds->array_val[i], sc.vm_dynamic_strings[i])) return fail("Invalid JSON vm_dynamic_string");
                    }
                }
                if (!json_to_entity_id(jsc->find("last_event_entity"), sc.last_event_entity, true) ||
                    !json_to_f32(jsc->find("last_event_float"), sc.last_event_float) ||
                    !json_to_u32(jsc->find("last_event_str_idx"), sc.last_event_str_idx) ||
                    !json_to_u32(jsc->find("paused_pc"), sc.paused_pc) ||
                    !json_to_u32(jsc->find("paused_node_id"), sc.paused_node_id) ||
                    !json_to_bool(jsc->find("is_paused"), sc.is_paused)) {
                    return fail("Invalid extended fields in JSON script");
                }
            }
            ent.script = std::move(sc);
        }
        if (const JsonValue* jai = je.find("ai_agent")) {
            if (!jai->is_object()) return fail("Invalid JSON ai_agent");
            SaveAiAgentState ai{};
            if (const JsonValue* hf = jai->find("has_facing")) {
                if (!json_to_bool(hf, ai.has_facing)) return fail("Invalid JSON ai_agent.has_facing");
                if (ai.has_facing && !json_to_f3(jai->find("facing"), ai.facing)) {
                    return fail("Invalid JSON ai_agent.facing");
                }
            }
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

    // Extended DET2 top-level JSON sections
    if (const JsonValue* jap = root.find("physics_active_pairs")) {
        if (!jap->is_array() || jap->array_val.size() > kMaxSavePhysicsPairs) return fail("Invalid JSON physics_active_pairs");
        out.physics_active_pairs.resize(jap->array_val.size());
        for (size_t i = 0u; i < jap->array_val.size(); ++i) {
            const JsonValue& o = jap->array_val[i];
            auto& ap = out.physics_active_pairs[i];
            if (!o.is_object() ||
                !json_to_entity_id(o.find("entity_a"), ap.entity_a, true) ||
                !json_to_entity_id(o.find("entity_b"), ap.entity_b, true) ||
                !json_to_f3(o.find("normal"), ap.normal) ||
                !json_to_f3(o.find("point"), ap.point) ||
                !json_to_f32(o.find("impulse"), ap.impulse) ||
                !json_to_bool(o.find("is_trigger"), ap.is_trigger)) {
                return fail("Invalid JSON physics_active_pair");
            }
        }
    }
    if (const JsonValue* jj = root.find("physics_joints")) {
        if (!jj->is_array() || jj->array_val.size() > kMaxSavePhysicsJoints) return fail("Invalid JSON physics_joints");
        out.physics_joints.resize(jj->array_val.size());
        for (size_t i = 0u; i < jj->array_val.size(); ++i) {
            const JsonValue& o = jj->array_val[i];
            auto& j = out.physics_joints[i];
            uint32_t jt = 0u;
            Float3 llin{}, lang{};
            if (!o.is_object() ||
                !json_to_u32(o.find("type"), jt) || jt > 4u ||
                !json_to_entity_id(o.find("entity_a"), j.entity_a, true) ||
                !json_to_entity_id(o.find("entity_b"), j.entity_b, true) ||
                !json_to_f3(o.find("local_anchor_a"), j.local_anchor_a) ||
                !json_to_f3(o.find("local_anchor_b"), j.local_anchor_b) ||
                !json_to_f3(o.find("local_axis_a"), j.local_axis_a) ||
                !json_to_f3(o.find("local_axis_b"), j.local_axis_b) ||
                !json_to_quat(o.find("reference_rotation"), j.reference_rotation) ||
                !json_to_bool(o.find("use_current_relative_rotation"), j.use_current_relative_rotation) ||
                !json_to_f32(o.find("desc_rest_length"), j.desc_rest_length) ||
                !json_to_f32(o.find("min_distance"), j.min_distance) ||
                !json_to_f32(o.find("max_distance"), j.max_distance) ||
                !json_to_bool(o.find("enable_limits"), j.enable_limits) ||
                !json_to_f32(o.find("lower_limit"), j.lower_limit) ||
                !json_to_f32(o.find("upper_limit"), j.upper_limit) ||
                !json_to_bool(o.find("enable_motor"), j.enable_motor) ||
                !json_to_f32(o.find("motor_target_velocity"), j.motor_target_velocity) ||
                !json_to_f32(o.find("max_motor_force"), j.max_motor_force) ||
                !json_to_f32(o.find("compliance"), j.compliance) ||
                !json_to_f32(o.find("damping"), j.damping) ||
                !json_to_f32(o.find("break_force"), j.break_force) ||
                !json_to_bool(o.find("collide_connected"), j.collide_connected) ||
                !json_to_quat(o.find("q_ref"), j.q_ref) ||
                !json_to_f32(o.find("rest_length"), j.rest_length) ||
                !json_to_bool(o.find("broken"), j.broken) ||
                !json_to_f3(o.find("lambda_lin"), llin) ||
                !json_to_f3(o.find("lambda_ang"), lang) ||
                !json_to_f32(o.find("lambda_limit"), j.lambda_limit) ||
                !json_to_f32(o.find("lambda_motor"), j.lambda_motor)) {
                return fail("Invalid JSON physics_joint");
            }
            j.type = static_cast<uint8_t>(jt);
            j.lambda_lin = {llin.x, llin.y, llin.z};
            j.lambda_ang = {lang.x, lang.y, lang.z};
        }
    }
    if (const JsonValue* jps = root.find("particles")) {
        if (!jps->is_object()) return fail("Invalid JSON particles");
        SaveParticleSystemState ps{};
        if (!json_to_u64(jps->find("session_rng_seed"), ps.session_rng_seed)) {
            return fail("Invalid JSON particles.session_rng_seed");
        }
        if (const JsonValue* jem = jps->find("emitters")) {
            if (!jem->is_array() || jem->array_val.size() > kMaxSaveParticleEmitters) return fail("Invalid JSON particles.emitters");
            ps.emitters.resize(jem->array_val.size());
            for (size_t i = 0u; i < jem->array_val.size(); ++i) {
                const JsonValue& o = jem->array_val[i];
                auto& em = ps.emitters[i];
                if (!o.is_object() ||
                    !json_to_entity_id(o.find("entity_id"), em.entity_id, true) ||
                    !json_to_str(o.find("entity_name"), em.entity_name) ||
                    !json_to_u32(o.find("parent_cap"), em.parent_cap) ||
                    !json_to_u32(o.find("sub_slots"), em.sub_slots) ||
                    !json_to_u32(o.find("ring_cursor"), em.ring_cursor) ||
                    !json_to_u32(o.find("tick_index"), em.tick_index) ||
                    !json_to_f32(o.find("spawn_accum"), em.spawn_accum) ||
                    !json_to_f32(o.find("burst_timer"), em.burst_timer) ||
                    !json_to_bool(o.find("initial_burst_done"), em.initial_burst_done) ||
                    !json_to_u64(o.find("total_spawned"), em.total_spawned) ||
                    !json_to_u64(o.find("sub_emits"), em.sub_emits) ||
                    !json_to_u32(o.find("alive_count"), em.alive_count)) {
                    return fail("Invalid JSON particle emitter");
                }
                if (const JsonValue* jp = o.find("particles")) {
                    if (!jp->is_array() || jp->array_val.size() > kMaxSaveParticlesPerEmitter) return fail("Invalid JSON emitter.particles");
                    em.particles.resize(jp->array_val.size());
                    for (size_t pi = 0u; pi < jp->array_val.size(); ++pi) {
                        const JsonValue& po = jp->array_val[pi];
                        if (!po.is_object() ||
                            !json_to_f4(po.find("pos_age"), em.particles[pi].pos_age) ||
                            !json_to_f4(po.find("vel_lifetime"), em.particles[pi].vel_lifetime) ||
                            !json_to_f4(po.find("color"), em.particles[pi].color) ||
                            !json_to_f4(po.find("size_rot_ang_flags"), em.particles[pi].size_rot_ang_flags)) {
                            return fail("Invalid JSON particle record");
                        }
                    }
                }
                if (const JsonValue* jb = o.find("pending_bursts")) {
                    if (!jb->is_array() || jb->array_val.size() > kMaxSavePendingEvents) return fail("Invalid JSON emitter.pending_bursts");
                    em.pending_bursts.resize(jb->array_val.size());
                    for (size_t bi = 0u; bi < jb->array_val.size(); ++bi) {
                        if (!json_to_burst(&jb->array_val[bi], em.pending_bursts[bi])) return fail("Invalid JSON emitter burst");
                    }
                }
                if (const JsonValue* jr = o.find("ribbon_points")) {
                    if (!jr->is_array() || jr->array_val.size() > kMaxSaveRibbonPoints) return fail("Invalid JSON emitter.ribbon_points");
                    em.ribbon_points.resize(jr->array_val.size());
                    for (size_t ri = 0u; ri < jr->array_val.size(); ++ri) {
                        const JsonValue& ro = jr->array_val[ri];
                        if (!ro.is_object() ||
                            !json_to_f3(ro.find("position"), em.ribbon_points[ri].position) ||
                            !json_to_f32(ro.find("age"), em.ribbon_points[ri].age) ||
                            !json_to_f32(ro.find("max_age"), em.ribbon_points[ri].max_age)) {
                            return fail("Invalid JSON ribbon point");
                        }
                    }
                }
            }
        }
        if (const JsonValue* jeb = jps->find("pre_sync_entity_bursts")) {
            if (!jeb->is_array() || jeb->array_val.size() > kMaxSavePendingEvents) return fail("Invalid JSON pre_sync_entity_bursts");
            ps.pre_sync_entity_bursts.resize(jeb->array_val.size());
            for (size_t i = 0u; i < jeb->array_val.size(); ++i) {
                const JsonValue& o = jeb->array_val[i];
                if (!o.is_object() ||
                    !json_to_entity_id(o.find("entity_id"), ps.pre_sync_entity_bursts[i].entity_id, true) ||
                    !json_to_burst(o.find("burst"), ps.pre_sync_entity_bursts[i].burst)) {
                    return fail("Invalid JSON pre_sync_entity_burst");
                }
            }
        }
        if (const JsonValue* jnb = jps->find("pre_sync_name_bursts")) {
            if (!jnb->is_array() || jnb->array_val.size() > kMaxSavePendingEvents) return fail("Invalid JSON pre_sync_name_bursts");
            ps.pre_sync_name_bursts.resize(jnb->array_val.size());
            for (size_t i = 0u; i < jnb->array_val.size(); ++i) {
                const JsonValue& o = jnb->array_val[i];
                if (!o.is_object() ||
                    !json_to_str(o.find("entity_name"), ps.pre_sync_name_bursts[i].entity_name) ||
                    !json_to_burst(o.find("burst"), ps.pre_sync_name_bursts[i].burst)) {
                    return fail("Invalid JSON pre_sync_name_burst");
                }
            }
        }
        if (const JsonValue* jvgs = jps->find("vfx_graphs")) {
            if (!jvgs->is_array() || jvgs->array_val.size() > kMaxSaveVfxGraphs) {
                return fail("Invalid JSON particles.vfx_graphs");
            }
            ps.vfx_graphs.resize(jvgs->array_val.size());
            for (size_t vi = 0u; vi < jvgs->array_val.size(); ++vi) {
                const JsonValue& o = jvgs->array_val[vi];
                auto& vg = ps.vfx_graphs[vi];
                if (!o.is_object() ||
                    !json_to_entity_id(o.find("entity_id"), vg.entity_id, true) ||
                    !json_to_str(o.find("entity_name"), vg.entity_name) ||
                    !json_to_str(o.find("source_uri"), vg.source_uri) ||
                    !json_to_str(o.find("asset_json"), vg.asset_json) ||
                    !json_to_f3(o.find("origin_pos"), vg.origin_pos) ||
                    !json_to_quat(o.find("origin_rot"), vg.origin_rot) ||
                    !json_to_f32(o.find("elapsed_sec"), vg.elapsed_sec) ||
                    !json_to_u32(o.find("reload_generation"), vg.reload_generation) ||
                    !json_to_u32(o.find("failed_reload_count"), vg.failed_reload_count) ||
                    !json_to_str(o.find("last_reload_error"), vg.last_reload_error) ||
                    !json_to_bool(o.find("initialized"), vg.initialized)) {
                    return fail("Invalid JSON vfx_graph entry");
                }
                const JsonValue* jst = o.find("stages");
                if (!jst || !jst->is_array() || jst->array_val.size() > kMaxSaveVfxStages) {
                    return fail("Invalid JSON vfx_graph.stages");
                }
                vg.stages.resize(jst->array_val.size());
                for (size_t si = 0u; si < jst->array_val.size(); ++si) {
                    const JsonValue& so = jst->array_val[si];
                    auto& st = vg.stages[si];
                    const JsonValue* jov = so.find("live_override");
                    if (!so.is_object() || !jov || !jov->is_object() ||
                        !json_to_bool(jov->find("has_spawn_rate_scale"), st.live_override.has_spawn_rate_scale) ||
                        !json_to_f32(jov->find("spawn_rate_scale"), st.live_override.spawn_rate_scale) ||
                        !json_to_bool(jov->find("has_curl_strength"), st.live_override.has_curl_strength) ||
                        !json_to_f32(jov->find("curl_strength"), st.live_override.curl_strength) ||
                        !json_to_bool(jov->find("has_soft_fade_dist"), st.live_override.has_soft_fade_dist) ||
                        !json_to_f32(jov->find("soft_fade_dist"), st.live_override.soft_fade_dist) ||
                        !json_to_bool(jov->find("has_sub_emitters_enabled"), st.live_override.has_sub_emitters_enabled) ||
                        !json_to_bool(jov->find("sub_emitters_enabled"), st.live_override.sub_emitters_enabled) ||
                        !json_to_u32(so.find("ring_cursor"), st.ring_cursor) ||
                        !json_to_u32(so.find("tick_index"), st.tick_index) ||
                        !json_to_f32(so.find("elapsed_sec"), st.elapsed_sec) ||
                        !json_to_f32(so.find("spawn_accum"), st.spawn_accum) ||
                        !json_to_f32(so.find("uv_scroll_offset"), st.uv_scroll_offset) ||
                        !json_to_u64(so.find("total_spawned"), st.total_spawned) ||
                        !json_to_u64(so.find("collision_count"), st.collision_count) ||
                        !json_to_u64(so.find("sub_emit_count"), st.sub_emit_count) ||
                        !json_to_u32(so.find("alive_count"), st.alive_count) ||
                        !json_to_u32(so.find("fired_burst_mask"), st.fired_burst_mask) ||
                        !json_to_u32(so.find("texture_bindless_id"), st.texture_bindless_id) ||
                        !json_to_u64(so.find("mesh_asset_id"), st.mesh_asset_id)) {
                        return fail("Invalid JSON vfx_graph stage header");
                    }
                    if (const JsonValue* jp = so.find("particles")) {
                        if (!jp->is_array() || jp->array_val.size() > kMaxSaveParticlesPerEmitter) return fail("Invalid JSON vfx_graph particles");
                        st.particles.resize(jp->array_val.size());
                        for (size_t pi = 0u; pi < jp->array_val.size(); ++pi) {
                            const JsonValue& po = jp->array_val[pi];
                            if (!po.is_object() ||
                                !json_to_f4(po.find("pos_age"), st.particles[pi].pos_age) ||
                                !json_to_f4(po.find("vel_lifetime"), st.particles[pi].vel_lifetime) ||
                                !json_to_f4(po.find("color"), st.particles[pi].color) ||
                                !json_to_f4(po.find("size_rot_ang_flags"), st.particles[pi].size_rot_ang_flags)) {
                                return fail("Invalid JSON vfx_graph particle");
                            }
                        }
                    }
                    if (const JsonValue* jd = so.find("particle_depths")) {
                        if (!jd->is_array() || jd->array_val.size() > kMaxSaveParticlesPerEmitter) return fail("Invalid JSON vfx_graph particle_depths");
                        st.particle_depths.resize(jd->array_val.size());
                        for (size_t di = 0u; di < jd->array_val.size(); ++di) {
                            if (!json_to_u32(&jd->array_val[di], st.particle_depths[di])) return fail("Invalid JSON vfx_graph particle_depth");
                        }
                    }
                    if (const JsonValue* jm = so.find("mesh_states")) {
                        if (!jm->is_array() || jm->array_val.size() > kMaxSaveParticlesPerEmitter) return fail("Invalid JSON vfx_graph mesh_states");
                        st.mesh_states.resize(jm->array_val.size());
                        for (size_t mi = 0u; mi < jm->array_val.size(); ++mi) {
                            const JsonValue& mo = jm->array_val[mi];
                            if (!mo.is_object() ||
                                !json_to_quat(mo.find("rotation"), st.mesh_states[mi].rotation) ||
                                !json_to_f3(mo.find("angular_vel"), st.mesh_states[mi].angular_vel) ||
                                !json_to_f32(mo.find("scale"), st.mesh_states[mi].scale)) {
                                return fail("Invalid JSON vfx_graph mesh_state");
                            }
                        }
                    }
                    if (const JsonValue* jpb = so.find("pending_bursts")) {
                        if (!jpb->is_array() || jpb->array_val.size() > kMaxSavePendingEvents) return fail("Invalid JSON vfx_graph pending_bursts");
                        st.pending_bursts.resize(jpb->array_val.size());
                        for (size_t bi = 0u; bi < jpb->array_val.size(); ++bi) {
                            const JsonValue& pbo = jpb->array_val[bi];
                            auto& pb = st.pending_bursts[bi];
                            if (!pbo.is_object() ||
                                !json_to_u32(pbo.find("count"), pb.count) ||
                                !json_to_u32(pbo.find("depth"), pb.depth) ||
                                !json_to_bool(pbo.find("has_override_pos"), pb.has_override_pos) ||
                                !json_to_f3(pbo.find("override_pos"), pb.override_pos) ||
                                !json_to_bool(pbo.find("has_inherited_vel"), pb.has_inherited_vel) ||
                                !json_to_f3(pbo.find("inherited_vel"), pb.inherited_vel) ||
                                !json_to_f32(pbo.find("speed_scale"), pb.speed_scale)) {
                                return fail("Invalid JSON vfx_graph pending_burst");
                            }
                        }
                    }
                    if (const JsonValue* jrp = so.find("ribbon_points")) {
                        if (!jrp->is_array() || jrp->array_val.size() > kMaxSaveRibbonPoints) return fail("Invalid JSON vfx_graph ribbon_points");
                        st.ribbon_points.resize(jrp->array_val.size());
                        for (size_t ri = 0u; ri < jrp->array_val.size(); ++ri) {
                            const JsonValue& rpo = jrp->array_val[ri];
                            auto& rp = st.ribbon_points[ri];
                            if (!rpo.is_object() ||
                                !json_to_f3(rpo.find("position"), rp.position) ||
                                !json_to_f32(rpo.find("age"), rp.age) ||
                                !json_to_f32(rpo.find("max_age"), rp.max_age)) {
                                return fail("Invalid JSON vfx_graph ribbon_point");
                            }
                        }
                    }
                }
            }
        }
        out.particles = std::move(ps);
    }
    if (const JsonValue* jcr = root.find("crowd")) {
        if (!jcr->is_object()) return fail("Invalid JSON crowd");
        SaveCrowdState cr{};
        if (!json_to_u32(jcr->find("max_agents"), cr.max_agents)) return fail("Invalid JSON crowd.max_agents");
        if (const JsonValue* jag = jcr->find("agents")) {
            if (!jag->is_array() || jag->array_val.size() > kMaxSaveCrowdAgents) return fail("Invalid JSON crowd.agents");
            cr.agents.resize(jag->array_val.size());
            for (size_t i = 0u; i < jag->array_val.size(); ++i) {
                const JsonValue& o = jag->array_val[i];
                auto& ag = cr.agents[i];
                uint32_t st = 0u;
                if (!o.is_object() ||
                    !json_to_u32(o.find("handle"), ag.handle) ||
                    !json_to_entity_id(o.find("entity_id"), ag.entity_id, true) ||
                    !json_to_str(o.find("entity_name"), ag.entity_name) ||
                    !json_to_f32(o.find("radius"), ag.radius) ||
                    !json_to_f32(o.find("height"), ag.height) ||
                    !json_to_f32(o.find("max_speed"), ag.max_speed) ||
                    !json_to_f32(o.find("max_acceleration"), ag.max_acceleration) ||
                    !json_to_f32(o.find("avoidance_horizon"), ag.avoidance_horizon) ||
                    !json_to_f32(o.find("separation_weight"), ag.separation_weight) ||
                    !json_to_f32(o.find("arrival_tolerance"), ag.arrival_tolerance) ||
                    !json_to_bool(o.find("auto_replan"), ag.auto_replan) ||
                    !json_to_u32(o.find("include_flags"), ag.include_flags) ||
                    !json_to_u32(o.find("exclude_flags"), ag.exclude_flags) ||
                    !json_to_f3(o.find("search_extents"), ag.search_extents) ||
                    !json_to_bool(o.find("allow_off_mesh_links"), ag.allow_off_mesh_links) ||
                    !json_to_bool(o.find("allow_partial_path"), ag.allow_partial_path) ||
                    !json_to_u32(o.find("max_nodes_expanded"), ag.max_nodes_expanded) ||
                    !json_to_u32(o.find("state"), st) || st > 4u ||
                    !json_to_f3(o.find("position"), ag.position) ||
                    !json_to_f3(o.find("velocity"), ag.velocity) ||
                    !json_to_f3(o.find("desired_velocity"), ag.desired_velocity) ||
                    !json_to_f3(o.find("target"), ag.target) ||
                    !json_to_bool(o.find("has_target"), ag.has_target) ||
                    !json_to_u64(o.find("current_poly"), ag.current_poly) ||
                    !json_to_f32(o.find("path_total_length"), ag.path_total_length) ||
                    !json_to_bool(o.find("path_partial"), ag.path_partial) ||
                    !json_to_bool(o.find("path_valid"), ag.path_valid) ||
                    !json_to_u32(o.find("waypoint_index"), ag.waypoint_index) ||
                    !json_to_u64(o.find("last_nav_version"), ag.last_nav_version) ||
                    !json_to_u32(o.find("replan_count"), ag.replan_count)) {
                    return fail("Invalid JSON crowd agent");
                }
                ag.state = static_cast<uint8_t>(st);
                if (const JsonValue* jwp = o.find("waypoints")) {
                    if (!jwp->is_array() || jwp->array_val.size() > kMaxSaveCrowdWaypoints) return fail("Invalid JSON crowd waypoints");
                    ag.waypoints.resize(jwp->array_val.size());
                    for (size_t wi = 0u; wi < jwp->array_val.size(); ++wi) {
                        const JsonValue& wo = jwp->array_val[wi];
                        uint32_t omf = 0u;
                        if (!wo.is_object() ||
                            !json_to_f3(wo.find("position"), ag.waypoints[wi].position) ||
                            !json_to_u64(wo.find("poly_ref"), ag.waypoints[wi].poly_ref) ||
                            !json_to_u32(wo.find("off_mesh_flags"), omf) || omf > 255u) {
                            return fail("Invalid JSON crowd waypoint");
                        }
                        ag.waypoints[wi].off_mesh_flags = static_cast<uint8_t>(omf);
                    }
                }
                if (const JsonValue* jpc = o.find("poly_corridor")) {
                    if (!jpc->is_array() || jpc->array_val.size() > kMaxSaveCrowdWaypoints) return fail("Invalid JSON crowd corridor");
                    ag.poly_corridor.resize(jpc->array_val.size());
                    for (size_t pi = 0u; pi < jpc->array_val.size(); ++pi) {
                        if (!json_to_u64(&jpc->array_val[pi], ag.poly_corridor[pi])) return fail("Invalid JSON crowd poly");
                    }
                }
            }
        }
        out.crowd = std::move(cr);
    }
    if (const JsonValue* jib = root.find("input_buffer")) {
        if (!jib->is_object()) return fail("Invalid JSON input_buffer");
        SaveInputBufferState ib{};
        uint32_t hm = 0u, pmp = 0u, pmr = 0u, smp = 0u, smr = 0u, km = 0u;
        if (!json_to_f32(jib->find("buffer_window_sec"), ib.buffer_window_sec) ||
            !json_to_u32(jib->find("held_actions"), ib.held_actions) ||
            !json_to_u32(jib->find("pending_pressed"), ib.pending_pressed) ||
            !json_to_u32(jib->find("pending_released"), ib.pending_released) ||
            !json_to_u32(jib->find("step_just_pressed"), ib.step_just_pressed) ||
            !json_to_u32(jib->find("step_just_released"), ib.step_just_released) ||
            !json_to_u32(jib->find("buffered_press_active"), ib.buffered_press_active) ||
            !json_to_f2(jib->find("mouse_pos"), ib.mouse_pos) ||
            !json_to_u32(jib->find("held_mouse"), hm) || hm > 255u ||
            !json_to_u32(jib->find("pending_mouse_pressed"), pmp) || pmp > 255u ||
            !json_to_u32(jib->find("pending_mouse_released"), pmr) || pmr > 255u ||
            !json_to_u32(jib->find("step_mouse_pressed"), smp) || smp > 255u ||
            !json_to_u32(jib->find("step_mouse_released"), smr) || smr > 255u ||
            !json_to_u32(jib->find("key_mods"), km) || km > 255u ||
            !json_to_str(jib->find("pending_text_input"), ib.pending_text_input) ||
            !json_to_str(jib->find("step_text_input"), ib.step_text_input)) {
            return fail("Invalid JSON input_buffer fields");
        }
        ib.held_mouse = static_cast<uint8_t>(hm);
        ib.pending_mouse_pressed = static_cast<uint8_t>(pmp);
        ib.pending_mouse_released = static_cast<uint8_t>(pmr);
        ib.step_mouse_pressed = static_cast<uint8_t>(smp);
        ib.step_mouse_released = static_cast<uint8_t>(smr);
        ib.key_mods = static_cast<uint8_t>(km);
        auto read_f32_arr = [&](const char* k, std::vector<float>& dst) -> bool {
            const JsonValue* a = jib->find(k);
            if (!a || !a->is_array() || a->array_val.size() > 64u) return false;
            dst.resize(a->array_val.size());
            for (size_t i = 0u; i < a->array_val.size(); ++i) {
                if (!json_to_f32(&a->array_val[i], dst[i])) return false;
            }
            return true;
        };
        auto read_u16_arr = [&](const char* k, std::vector<uint16_t>& dst) -> bool {
            const JsonValue* a = jib->find(k);
            if (!a || !a->is_array() || a->array_val.size() > 512u) return false;
            dst.resize(a->array_val.size());
            for (size_t i = 0u; i < a->array_val.size(); ++i) {
                if (!json_to_u16(&a->array_val[i], dst[i])) return false;
            }
            return true;
        };
        if (!read_f32_arr("buffered_press_ttl", ib.buffered_press_ttl) ||
            !read_f32_arr("axes", ib.axes) ||
            !read_u16_arr("held_keys", ib.held_keys) ||
            !read_u16_arr("pending_key_pressed", ib.pending_key_pressed) ||
            !read_u16_arr("pending_key_released", ib.pending_key_released) ||
            !read_u16_arr("step_key_pressed", ib.step_key_pressed) ||
            !read_u16_arr("step_key_released", ib.step_key_released)) {
            return fail("Invalid JSON input_buffer arrays");
        }
        out.input_buffer = std::move(ib);
    }
    if (const JsonValue* jsnd = root.find("ai_pending_sounds")) {
        if (!jsnd->is_array() || jsnd->array_val.size() > kMaxSavePendingEvents) return fail("Invalid JSON ai_pending_sounds");
        out.ai_pending_sounds.resize(jsnd->array_val.size());
        for (size_t i = 0u; i < jsnd->array_val.size(); ++i) {
            const JsonValue& o = jsnd->array_val[i];
            auto& s = out.ai_pending_sounds[i];
            if (!o.is_object() ||
                !json_to_f3(o.find("position"), s.position) ||
                !json_to_f32(o.find("loudness"), s.loudness) ||
                !json_to_entity_id(o.find("source_id"), s.source_id, true) ||
                !json_to_str(o.find("tag"), s.tag) ||
                !json_to_u32(o.find("team_id"), s.team_id)) {
                return fail("Invalid JSON ai_pending_sound");
            }
        }
    }
    if (const JsonValue* jev = root.find("script_pending_events")) {
        if (!jev->is_array() || jev->array_val.size() > kMaxSavePendingEvents) return fail("Invalid JSON script_pending_events");
        out.script_pending_events.resize(jev->array_val.size());
        for (size_t i = 0u; i < jev->array_val.size(); ++i) {
            const JsonValue& o = jev->array_val[i];
            auto& ev = out.script_pending_events[i];
            if (!o.is_object() ||
                !json_to_str(o.find("event_name"), ev.event_name) ||
                !json_to_entity_id(o.find("source_id"), ev.source_id, true) ||
                !json_to_f32(o.find("float_arg"), ev.float_arg) ||
                !json_to_str(o.find("string_arg"), ev.string_arg)) {
                return fail("Invalid JSON script_pending_event");
            }
        }
    }
    if (const JsonValue* jpl = root.find("plugin_states")) {
        if (!jpl->is_array() || jpl->array_val.size() > kMaxSavePluginStates) return fail("Invalid JSON plugin_states");
        out.plugin_states.resize(jpl->array_val.size());
        for (size_t i = 0u; i < jpl->array_val.size(); ++i) {
            const JsonValue& o = jpl->array_val[i];
            auto& ps = out.plugin_states[i];
            const JsonValue* jhex = o.find("data_hex");
            if (!o.is_object() ||
                !json_to_str(o.find("plugin_name"), ps.plugin_name) ||
                !jhex || !jhex->is_string() ||
                !hex_to_bytes(jhex->string_val, ps.data, kMaxSaveBlobBytes)) {
                return fail("Invalid JSON plugin_state");
            }
        }
    }
    if (const JsonValue* jde = root.find("destruction_env")) {
        if (!jde->is_object()) return fail("Invalid JSON destruction_env");
        SaveDestructionEnvState de{};
        if (!json_to_u32(jde->find("max_active_debris"), de.max_active_debris) ||
            !json_to_f32(jde->find("debris_lifetime_sec"), de.debris_lifetime_sec) ||
            !json_to_u64(jde->find("next_event_id"), de.next_event_id) ||
            !json_to_u64(jde->find("next_debris_id"), de.next_debris_id) ||
            !json_to_u32(jde->find("max_foliage_bends"), de.max_foliage_bends) ||
            !json_to_u32(jde->find("max_surface_ripples"), de.max_surface_ripples) ||
            !json_to_u32(jde->find("next_bend_id"), de.next_bend_id) ||
            !json_to_u32(jde->find("next_ripple_id"), de.next_ripple_id) ||
            !json_to_f32(jde->find("water_surface_y"), de.water_surface_y)) {
            return fail("Invalid JSON destruction_env header");
        }
        if (const JsonValue* jds = jde->find("destructibles")) {
            if (!jds->is_array() || jds->array_val.size() > kMaxSaveDestructibles) {
                return fail("Invalid JSON destructibles");
            }
            de.destructibles.resize(jds->array_val.size());
            for (size_t i = 0u; i < jds->array_val.size(); ++i) {
                const JsonValue& o = jds->array_val[i];
                auto& d = de.destructibles[i];
                const JsonValue* jch = o.find("chunk_health");
                const JsonValue* jbr = o.find("chunk_broken");
                const JsonValue* jpx = o.find("intact_chunk_entity_ids");
                if (!o.is_object() ||
                    !json_to_entity_id(o.find("source_entity_id"), d.source_entity_id, true) ||
                    !json_to_f3(o.find("anchor_pos"), d.anchor_pos) ||
                    !json_to_quat(o.find("anchor_rot"), d.anchor_rot) ||
                    !json_to_f32(o.find("health"), d.health) ||
                    !json_to_f32(o.find("max_health"), d.max_health) ||
                    !json_to_f32(o.find("fracture_threshold"), d.fracture_threshold) ||
                    !json_to_f32(o.find("blast_impulse_scale"), d.blast_impulse_scale) ||
                    !json_to_f32(o.find("total_mass"), d.total_mass) ||
                    !json_to_f32(o.find("breach_fraction"), d.breach_fraction) ||
                    !json_to_u32(o.find("material_tag"), d.material_tag) ||
                    !json_to_u32(o.find("net_id"), d.net_id) ||
                    !json_to_u64(o.find("debris_mesh_asset_id"), d.debris_mesh_asset_id) ||
                    !json_to_f4(o.find("debris_color"), d.debris_color) ||
                    !json_to_f32(o.find("debris_metallic"), d.debris_metallic) ||
                    !json_to_f32(o.find("debris_roughness"), d.debris_roughness) ||
                    !json_to_u32(o.find("debris_collision_layer"), d.debris_collision_layer) ||
                    !json_to_u32(o.find("debris_collision_mask"), d.debris_collision_mask) ||
                    !json_to_u32(o.find("nav_obstacle_handle"), d.nav_obstacle_handle) ||
                    !json_to_f3(o.find("nav_bounds_min"), d.nav_bounds_min) ||
                    !json_to_f3(o.find("nav_bounds_max"), d.nav_bounds_max) ||
                    !json_to_bool(o.find("nav_breached"), d.nav_breached) ||
                    !json_to_bool(o.find("intact_mesh_hidden"), d.intact_mesh_hidden) ||
                    !json_to_f3(o.find("pattern_half_extents"), d.pattern_half_extents) ||
                    !json_to_u64(o.find("pattern_seed"), d.pattern_seed) ||
                    !json_to_bool(o.find("pattern_anchor_bottom"), d.pattern_anchor_bottom) ||
                    !json_to_u32(o.find("chunk_count"), d.chunk_count) ||
                    !jch || !jch->is_array() || jch->array_val.size() != d.chunk_count ||
                    !jbr || !jbr->is_array() || jbr->array_val.size() != d.chunk_count) {
                    return fail("Invalid JSON destructible entry");
                }
                d.chunk_health.resize(d.chunk_count);
                d.chunk_broken.resize(d.chunk_count);
                for (uint32_t ci = 0u; ci < d.chunk_count; ++ci) {
                    uint32_t bv = 0u;
                    if (!json_to_f32(&jch->array_val[ci], d.chunk_health[ci]) ||
                        !json_to_u32(&jbr->array_val[ci], bv) || bv > 1u) {
                        return fail("Invalid JSON destructible chunk arrays");
                    }
                    d.chunk_broken[ci] = static_cast<uint8_t>(bv);
                }
                if (jpx && jpx->is_array()) {
                    if (jpx->array_val.size() > kMaxSaveFractureChunks) {
                        return fail("Invalid JSON intact_chunk_entity_ids");
                    }
                    d.intact_chunk_entity_ids.resize(jpx->array_val.size());
                    for (size_t pi = 0u; pi < jpx->array_val.size(); ++pi) {
                        if (!json_to_entity_id(&jpx->array_val[pi], d.intact_chunk_entity_ids[pi], true)) {
                            return fail("Invalid JSON intact_chunk_entity_id");
                        }
                    }
                }
            }
        }
        if (const JsonValue* jdp = jde->find("debris_pool")) {
            if (!jdp->is_array() || jdp->array_val.size() > kMaxSaveDebris) {
                return fail("Invalid JSON debris_pool");
            }
            de.debris_pool.resize(jdp->array_val.size());
            for (size_t i = 0u; i < jdp->array_val.size(); ++i) {
                const JsonValue& o = jdp->array_val[i];
                auto& dp = de.debris_pool[i];
                if (!o.is_object() ||
                    !json_to_u64(o.find("debris_id"), dp.debris_id) ||
                    !json_to_entity_id(o.find("debris_entity_id"), dp.debris_entity_id, true) ||
                    !json_to_entity_id(o.find("source_entity_id"), dp.source_entity_id, true) ||
                    !json_to_u32(o.find("chunk_index"), dp.chunk_index) ||
                    !json_to_f32(o.find("age_sec"), dp.age_sec) ||
                    !json_to_f32(o.find("lifetime_sec"), dp.lifetime_sec) ||
                    !json_to_f3(o.find("half_extents"), dp.half_extents) ||
                    !json_to_u32(o.find("material_tag"), dp.material_tag)) {
                    return fail("Invalid JSON debris_pool entry");
                }
            }
        }
        if (const JsonValue* jfb = jde->find("foliage_bends")) {
            if (!jfb->is_array() || jfb->array_val.size() > kMaxSaveFoliageBends) {
                return fail("Invalid JSON foliage_bends");
            }
            de.foliage_bends.resize(jfb->array_val.size());
            for (size_t i = 0u; i < jfb->array_val.size(); ++i) {
                const JsonValue& o = jfb->array_val[i];
                auto& fb = de.foliage_bends[i];
                if (!o.is_object() ||
                    !json_to_f3(o.find("pos"), fb.pos) ||
                    !json_to_f3(o.find("dir"), fb.dir) ||
                    !json_to_f32(o.find("radius"), fb.radius) ||
                    !json_to_f32(o.find("strength"), fb.strength) ||
                    !json_to_f32(o.find("decay_rate"), fb.decay_rate) ||
                    !json_to_f32(o.find("age_sec"), fb.age_sec) ||
                    !json_to_u32(o.find("stamp_id"), fb.stamp_id)) {
                    return fail("Invalid JSON foliage_bend entry");
                }
            }
        }
        if (const JsonValue* jsr = jde->find("surface_ripples")) {
            if (!jsr->is_array() || jsr->array_val.size() > kMaxSaveSurfaceRipples) {
                return fail("Invalid JSON surface_ripples");
            }
            de.surface_ripples.resize(jsr->array_val.size());
            for (size_t i = 0u; i < jsr->array_val.size(); ++i) {
                const JsonValue& o = jsr->array_val[i];
                auto& sr = de.surface_ripples[i];
                if (!o.is_object() ||
                    !json_to_f3(o.find("origin"), sr.origin) ||
                    !json_to_f32(o.find("radius"), sr.radius) ||
                    !json_to_f32(o.find("max_radius"), sr.max_radius) ||
                    !json_to_f32(o.find("speed"), sr.speed) ||
                    !json_to_f32(o.find("wavelength"), sr.wavelength) ||
                    !json_to_f32(o.find("amplitude"), sr.amplitude) ||
                    !json_to_f32(o.find("decay"), sr.decay) ||
                    !json_to_f32(o.find("age_sec"), sr.age_sec) ||
                    !json_to_u32(o.find("ripple_id"), sr.ripple_id)) {
                    return fail("Invalid JSON surface_ripple entry");
                }
            }
        }
        out.destruction_env = std::move(de);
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
    save.meta.prefab_spawn_seq = ctx.prefab_spawn_seq;
    save.meta.physics_rng_state = ctx.physics_rng_state;
    save.meta.ai_rng_state = ctx.ai_rng_state;
    save.meta.script_rng_state = ctx.script_rng_state;
    save.meta.world_origin = ctx.world_origin;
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
            SaveCharacterControllerState ccs{};
            ccs.radius = cc->radius;
            ccs.half_height = cc->half_height;
            ccs.max_slope_deg = cc->max_slope_deg;
            ccs.step_height = cc->step_height;
            ccs.skin_width = cc->skin_width;
            ccs.collision_layer = cc->collision_layer;
            ccs.collision_mask = cc->collision_mask;
            ccs.velocity = cc->velocity;
            ccs.ground_normal = cc->ground_normal;
            ccs.grounded = cc->grounded;
            ccs.hit_ceiling = cc->hit_ceiling;
            ccs.hit_wall = cc->hit_wall;
            ccs.stepped_up = cc->stepped_up;
            if (hooks.capture_character_controller_state) {
                hooks.capture_character_controller_state(e, ccs);
            }
            snap.character_controller = std::move(ccs);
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
            SaveAudioState aus{};
            aus.clip_id = au->clip_id;
            aus.volume = au->volume;
            aus.pitch = au->pitch;
            aus.min_distance = au->min_distance;
            aus.max_distance = au->max_distance;
            aus.looping = au->looping;
            aus.spatial = au->spatial;
            aus.playing = au->playing;
            aus.streamed = au->streamed;
            if (hooks.capture_audio_state) {
                hooks.capture_audio_state(e, aus);
            }
            snap.audio_source = aus;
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
    if (hooks.capture_extended_state) {
        if (auto ext_st = hooks.capture_extended_state(save); !ext_st) {
            return std::unexpected(ext_st.error());
        }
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

        if (se.script && !hooks.restore_script_state) {
            ecs::ScriptComponent sc{};
            if (const auto* prev_sc = world.get<ecs::ScriptComponent>(target)) {
                sc = *prev_sc;
            }
            sc.script_id = se.script->script_id;
            sc.enabled = se.script->enabled;
            world.add_component(target, sc);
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

    // 4. Restore Script, AI, Cloth, Hair, physics manifold, and CC runtime state now that all
    //    entities & entity_map_->by_id entries & hierarchies exist (so cross-entity VM refs resolve).
    if (hooks.restore_script_state) {
        for (const SaveEntitySnapshot& se : save.entities) {
            if (!se.script) continue;
            auto it = restored_by_id.find(se.id);
            if (it != restored_by_id.end()) {
                if (auto sst = hooks.restore_script_state(it->second, *se.script); !sst) {
                    rollback_world();
                    return std::unexpected(sst.error());
                }
            }
        }
    }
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
    if (hooks.restore_character_controller_state) {
        for (const SaveEntitySnapshot& se : save.entities) {
            if (!se.character_controller) continue;
            auto it = restored_by_id.find(se.id);
            if (it != restored_by_id.end()) {
                if (auto st = hooks.restore_character_controller_state(it->second, *se.character_controller); !st) {
                    rollback_world();
                    return std::unexpected(st.error());
                }
            }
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
