#pragma once

#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace stratum::particles {

template <typename T>
struct ParticleAllocator {
    using value_type = T;

    ParticleAllocator() noexcept = default;
    template <typename U>
    ParticleAllocator(const ParticleAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n == 0u) return nullptr;
        return tracked_container_alloc<T>(n * sizeof(T), alignof(T), MemoryTag::Particles);
    }

    void deallocate(T* p, size_t n) noexcept {
        if (!p || n == 0u) return;
        tracked_container_free(p, n * sizeof(T), MemoryTag::Particles);
    }

    template <typename U>
    bool operator==(const ParticleAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using ParticleVec = std::vector<T, ParticleAllocator<T>>;

enum class EmitterShape : uint8_t {
    Point = 0,
    Sphere = 1,
    Cone = 2,
    Box = 3,
    Circle = 4
};

enum class ParticleBlendMode : uint8_t {
    Additive = 0,
    AlphaBlend = 1
};

enum class ParticleSpace : uint8_t {
    World = 0,
    Local = 1
};

enum class SubEmitterTrigger : uint8_t {
    None = 0,
    OnDeath = 1,
    OnBirth = 2
};

static constexpr uint32_t kMaxCurveKeys = 4u;
static constexpr uint32_t kMaxSubSlotsPerParent = 8u;
static constexpr uint32_t kMaxParticlesPerEmitter = 16384u;
static constexpr uint32_t kMaxRibbonPoints = 256u;

// Deterministic PCG32 hash matching shaders/particles.comp bit-for-bit.
[[nodiscard]] constexpr uint32_t pcg_hash(uint32_t v) noexcept {
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Uniform float in [0, 1) using exact 24-bit IEEE-754 mantissa scaling (CPU/GPU bit-exact).
[[nodiscard]] constexpr float pcg_unorm(uint32_t& state) noexcept {
    state = pcg_hash(state);
    return static_cast<float>(state & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

[[nodiscard]] constexpr float pcg_range(uint32_t& state, float lo, float hi) noexcept {
    return lo + (hi - lo) * pcg_unorm(state);
}

struct ColorCurve {
    std::array<Float4, kMaxCurveKeys> values{
        Float4{1.0f, 0.92f, 0.65f, 1.0f},
        Float4{1.0f, 0.48f, 0.12f, 0.85f},
        Float4{0.65f, 0.16f, 0.04f, 0.35f},
        Float4{0.20f, 0.05f, 0.02f, 0.0f}
    };
    std::array<float, kMaxCurveKeys> times{0.0f, 0.35f, 0.72f, 1.0f};
    uint32_t count = 4u;

    [[nodiscard]] Float4 evaluate(float u) const noexcept {
        const uint32_t n = std::clamp(count, 1u, kMaxCurveKeys);
        const float t = std::clamp(u, 0.0f, 1.0f);
        if (n == 1u || t <= times[0]) {
            return values[0];
        }
        for (uint32_t i = 0u; i + 1u < n; ++i) {
            if (t <= times[i + 1u]) {
                const float span = times[i + 1u] - times[i];
                const float f = (span > 1e-6f) ? std::clamp((t - times[i]) / span, 0.0f, 1.0f) : 1.0f;
                const Float4& a = values[i];
                const Float4& b = values[i + 1u];
                return Float4{
                    a.x + (b.x - a.x) * f,
                    a.y + (b.y - a.y) * f,
                    a.z + (b.z - a.z) * f,
                    a.w + (b.w - a.w) * f
                };
            }
        }
        return values[n - 1u];
    }
};

struct SizeCurve {
    std::array<float, kMaxCurveKeys> values{0.16f, 0.28f, 0.18f, 0.04f};
    std::array<float, kMaxCurveKeys> times{0.0f, 0.25f, 0.70f, 1.0f};
    uint32_t count = 4u;

    [[nodiscard]] float evaluate(float u) const noexcept {
        const uint32_t n = std::clamp(count, 1u, kMaxCurveKeys);
        const float t = std::clamp(u, 0.0f, 1.0f);
        if (n == 1u || t <= times[0]) {
            return std::max(0.0f, values[0]);
        }
        for (uint32_t i = 0u; i + 1u < n; ++i) {
            if (t <= times[i + 1u]) {
                const float span = times[i + 1u] - times[i];
                const float f = (span > 1e-6f) ? std::clamp((t - times[i]) / span, 0.0f, 1.0f) : 1.0f;
                return std::max(0.0f, values[i] + (values[i + 1u] - values[i]) * f);
            }
        }
        return std::max(0.0f, values[n - 1u]);
    }
};

struct SubEmitterConfig {
    SubEmitterTrigger trigger = SubEmitterTrigger::None;
    uint32_t emit_count = 3u;
    float speed_min = 1.2f;
    float speed_max = 3.0f;
    float lifetime_min = 0.25f;
    float lifetime_max = 0.55f;
    float size_start = 0.10f;
    float size_end = 0.01f;
    Float4 color_start{1.0f, 0.88f, 0.42f, 1.0f};
    Float4 color_end{1.0f, 0.22f, 0.02f, 0.0f};
    float gravity_scale = 0.6f;
    float drag = 0.4f;
    std::string target_emitter_name;
};

struct RibbonTrailConfig {
    bool enabled = false;
    uint32_t max_points = 32u;
    float lifetime_sec = 0.65f;
    float min_vertex_distance = 0.05f;
    float width_start = 0.22f;
    float width_end = 0.02f;
    Float4 color_start{1.0f, 0.78f, 0.25f, 0.95f};
    Float4 color_end{0.95f, 0.32f, 0.05f, 0.0f};
    ParticleBlendMode blend_mode = ParticleBlendMode::Additive;
    float soft_fade_dist = 0.35f;
};

struct ParticleEmitterDesc {
    uint32_t seed = 1337u;
    uint32_t max_particles = 256u;
    float spawn_rate = 24.0f;
    uint32_t burst_count = 0u;
    float burst_interval = 0.0f;
    float lifetime_min = 0.6f;
    float lifetime_max = 1.4f;
    EmitterShape shape = EmitterShape::Point;
    float shape_radius = 0.35f;
    float cone_angle_deg = 25.0f;
    Float3 box_extents{0.5f, 0.5f, 0.5f};
    Float3 emit_direction{0.0f, 1.0f, 0.0f};
    float speed_min = 1.0f;
    float speed_max = 2.5f;
    float spread_deg = 15.0f;
    float gravity_scale = 0.0f;
    float drag = 0.25f;
    float angular_vel_min = -1.5f;
    float angular_vel_max = 1.5f;
    ParticleSpace space = ParticleSpace::World;
    ParticleBlendMode blend_mode = ParticleBlendMode::Additive;
    float soft_fade_dist = 0.4f;
    ColorCurve color_curve{};
    SizeCurve size_curve{};
    SubEmitterConfig sub_emitter{};
    RibbonTrailConfig ribbon{};
    uint64_t texture_asset_id = 0u;
    std::string vfx_uri;
    bool looping = true;
    bool enabled = true;
    bool use_gpu_compute = true;

    [[nodiscard]] static ParticleEmitterDesc from_component(const ecs::ParticleEmitterComponent& c) {
        auto fin = [](float v, float fallback) noexcept -> float {
            return std::isfinite(v) ? v : fallback;
        };
        auto fin_clamped = [](float v, float fallback, float lo, float hi) noexcept -> float {
            return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
        };
        auto fin_f3 = [](Float3 v, Float3 fallback) noexcept -> Float3 {
            return Float3{
                std::isfinite(v.x) ? v.x : fallback.x,
                std::isfinite(v.y) ? v.y : fallback.y,
                std::isfinite(v.z) ? v.z : fallback.z
            };
        };
        auto fin_f4 = [](Float4 v, Float4 fallback) noexcept -> Float4 {
            return Float4{
                std::isfinite(v.x) ? v.x : fallback.x,
                std::isfinite(v.y) ? v.y : fallback.y,
                std::isfinite(v.z) ? v.z : fallback.z,
                std::isfinite(v.w) ? v.w : fallback.w
            };
        };

        ParticleEmitterDesc d{};
        d.seed = c.seed;
        d.max_particles = std::clamp(c.max_particles, 1u, kMaxParticlesPerEmitter);
        d.spawn_rate = fin_clamped(c.spawn_rate, 0.0f, 0.0f, 1.0e6f);
        d.burst_count = std::min(c.burst_count, d.max_particles);
        d.burst_interval = fin_clamped(c.burst_interval, 0.0f, 0.0f, 1.0e6f);
        d.lifetime_min = fin_clamped(c.lifetime_min, 0.6f, 0.01f, 3600.0f);
        d.lifetime_max = std::max(d.lifetime_min, fin_clamped(c.lifetime_max, d.lifetime_min, 0.01f, 3600.0f));
        d.shape = (c.shape <= 4u) ? static_cast<EmitterShape>(c.shape) : EmitterShape::Point;
        d.shape_radius = fin_clamped(c.shape_radius, 0.35f, 0.0f, 1.0e4f);
        d.cone_angle_deg = fin_clamped(c.cone_angle_deg, 25.0f, 0.0f, 89.5f);
        const Float3 raw_box = fin_f3(c.box_extents, Float3{0.5f, 0.5f, 0.5f});
        d.box_extents = Float3{
            std::clamp(raw_box.x, 0.0f, 1.0e4f),
            std::clamp(raw_box.y, 0.0f, 1.0e4f),
            std::clamp(raw_box.z, 0.0f, 1.0e4f)
        };
        d.emit_direction = fin_f3(c.emit_direction, Float3{0.0f, 1.0f, 0.0f});
        d.speed_min = fin_clamped(c.speed_min, 1.0f, 0.0f, 1.0e4f);
        d.speed_max = std::max(d.speed_min, fin_clamped(c.speed_max, d.speed_min, 0.0f, 1.0e4f));
        d.spread_deg = fin_clamped(c.spread_deg, 15.0f, 0.0f, 180.0f);
        d.gravity_scale = fin_clamped(c.gravity_scale, 0.0f, -1.0e3f, 1.0e3f);
        d.drag = fin_clamped(c.drag, 0.25f, 0.0f, 1.0e3f);
        d.angular_vel_min = fin_clamped(c.angular_vel_min, -1.5f, -1.0e4f, 1.0e4f);
        d.angular_vel_max = std::max(d.angular_vel_min, fin_clamped(c.angular_vel_max, d.angular_vel_min, -1.0e4f, 1.0e4f));
        d.space = (c.space == 1u) ? ParticleSpace::Local : ParticleSpace::World;
        d.blend_mode = (c.blend_mode == 1u) ? ParticleBlendMode::AlphaBlend : ParticleBlendMode::Additive;
        d.soft_fade_dist = fin_clamped(c.soft_fade_dist, 0.4f, 0.0f, 1.0e4f);

        d.color_curve.count = std::clamp(c.color_key_count, 1u, kMaxCurveKeys);
        for (uint32_t i = 0u; i < kMaxCurveKeys; ++i) {
            d.color_curve.values[i] = fin_f4(c.color_keys[i], Float4{1.0f, 1.0f, 1.0f, 1.0f});
            float t = fin_clamped(c.color_times[i], static_cast<float>(i) / 3.0f, 0.0f, 1.0f);
            if (i > 0u && i < d.color_curve.count) {
                t = std::max(t, d.color_curve.times[i - 1u]);
            }
            d.color_curve.times[i] = t;
        }
        d.size_curve.count = std::clamp(c.size_key_count, 1u, kMaxCurveKeys);
        for (uint32_t i = 0u; i < kMaxCurveKeys; ++i) {
            d.size_curve.values[i] = std::clamp(fin(c.size_keys[i], 0.2f), 0.0f, 1.0e4f);
            float t = fin_clamped(c.size_times[i], static_cast<float>(i) / 3.0f, 0.0f, 1.0f);
            if (i > 0u && i < d.size_curve.count) {
                t = std::max(t, d.size_curve.times[i - 1u]);
            }
            d.size_curve.times[i] = t;
        }

        d.sub_emitter.trigger = (c.sub_emitter_trigger <= 2u)
            ? static_cast<SubEmitterTrigger>(c.sub_emitter_trigger)
            : SubEmitterTrigger::None;
        d.sub_emitter.emit_count = std::clamp(c.sub_emitter_count, 1u, kMaxSubSlotsPerParent);
        d.sub_emitter.speed_min = fin_clamped(c.sub_emitter_speed_min, 1.2f, 0.0f, 1.0e4f);
        d.sub_emitter.speed_max = std::max(d.sub_emitter.speed_min, fin_clamped(c.sub_emitter_speed_max, d.sub_emitter.speed_min, 0.0f, 1.0e4f));
        d.sub_emitter.lifetime_min = fin_clamped(c.sub_emitter_lifetime_min, 0.25f, 0.01f, 3600.0f);
        d.sub_emitter.lifetime_max = std::max(d.sub_emitter.lifetime_min, fin_clamped(c.sub_emitter_lifetime_max, d.sub_emitter.lifetime_min, 0.01f, 3600.0f));
        d.sub_emitter.size_start = std::clamp(fin(c.sub_emitter_size_start, 0.1f), 0.0f, 1.0e4f);
        d.sub_emitter.size_end = std::clamp(fin(c.sub_emitter_size_end, 0.01f), 0.0f, 1.0e4f);
        d.sub_emitter.color_start = fin_f4(c.sub_emitter_color_start, Float4{1.0f, 0.88f, 0.42f, 1.0f});
        d.sub_emitter.color_end = fin_f4(c.sub_emitter_color_end, Float4{1.0f, 0.22f, 0.02f, 0.0f});
        d.sub_emitter.gravity_scale = fin_clamped(c.sub_emitter_gravity_scale, 0.6f, -1.0e3f, 1.0e3f);
        d.sub_emitter.drag = fin_clamped(c.sub_emitter_drag, 0.4f, 0.0f, 1.0e3f);
        d.sub_emitter.target_emitter_name = c.sub_emitter_target;

        d.ribbon.enabled = c.ribbon_enabled;
        d.ribbon.max_points = std::clamp(c.ribbon_max_points, 2u, kMaxRibbonPoints);
        d.ribbon.lifetime_sec = fin_clamped(c.ribbon_lifetime, 0.65f, 0.02f, 3600.0f);
        d.ribbon.min_vertex_distance = fin_clamped(c.ribbon_min_dist, 0.05f, 0.001f, 1.0e4f);
        d.ribbon.width_start = fin_clamped(c.ribbon_width_start, 0.22f, 0.0f, 1.0e3f);
        d.ribbon.width_end = fin_clamped(c.ribbon_width_end, 0.02f, 0.0f, 1.0e3f);
        d.ribbon.color_start = fin_f4(c.ribbon_color_start, Float4{1.0f, 0.78f, 0.25f, 0.95f});
        d.ribbon.color_end = fin_f4(c.ribbon_color_end, Float4{0.95f, 0.32f, 0.05f, 0.0f});
        d.ribbon.blend_mode = d.blend_mode;
        d.ribbon.soft_fade_dist = d.soft_fade_dist;

        d.texture_asset_id = c.texture_asset_id;
        d.vfx_uri = c.vfx_uri;
        d.looping = c.looping;
        d.enabled = c.enabled;
        d.use_gpu_compute = c.use_gpu_compute;
        return d;
    }
};

// Shared 64-byte particle record matching shaders/particles.comp & shaders/particle_billboard.vert.
struct alignas(16) GpuParticle {
    Float4 pos_age{0.0f, 0.0f, 0.0f, 0.0f};            // xyz = position (world or local), w = age_sec
    Float4 vel_lifetime{0.0f, 0.0f, 0.0f, 0.0f};       // xyz = velocity, w = max_lifetime (>0 => alive)
    Float4 color{1.0f, 1.0f, 1.0f, 0.0f};              // current RGBA color
    Float4 size_rot_ang_flags{0.0f, 0.0f, 0.0f, 0.0f}; // x=size, y=rot_rad, z=ang_vel, w=flags (bit0: is_sub)

    [[nodiscard]] bool is_alive() const noexcept { return vel_lifetime.w > 0.0f; }
    [[nodiscard]] bool is_sub_particle() const noexcept { return size_rot_ang_flags.w >= 0.5f; }
};
static_assert(sizeof(GpuParticle) == 64);
static_assert(std::is_trivially_copyable_v<GpuParticle>);

// Shared 48-byte ribbon trail vertex matching shaders/particle_billboard.vert (SSBO pulled).
struct alignas(16) RibbonVertex {
    Float3 position{0.0f, 0.0f, 0.0f};
    float u = 0.0f;           // 0 at head (newest), 1 at tail (oldest)
    Float4 color{1.0f, 1.0f, 1.0f, 1.0f};
    float v = 0.0f;           // 0 or 1 across ribbon width
    float soft_fade = 0.35f;
    uint32_t blend_mode = 0u; // 0=Additive, 1=AlphaBlend
    uint32_t pad = 0u;
};
static_assert(sizeof(RibbonVertex) == 48);
static_assert(std::is_trivially_copyable_v<RibbonVertex>);

// Shared GPU compute simulation parameters per emitter per tick (std430 aligned).
struct alignas(16) GpuEmitterSimParams {
    Float4 emitter_pos_dt{0.0f, 0.0f, 0.0f, 0.0166667f};     // xyz = world pos, w = dt
    Float4 gravity_scale{0.0f, -9.81f, 0.0f, 0.0f};          // xyz = world gravity, w = gravity_scale
    Float4 emit_dir_drag{0.0f, 1.0f, 0.0f, 0.25f};           // xyz = emit dir, w = drag
    Float4 box_extents_radius{0.5f, 0.5f, 0.5f, 0.35f};      // xyz = box half-extents, w = shape_radius
    Float4 speed_life{1.0f, 2.5f, 0.6f, 1.4f};               // x=speed_min, y=speed_max, z=life_min, w=life_max
    Float4 cone_spread_ang{0.436f, 0.262f, -1.5f, 1.5f};     // x=cone_rad, y=spread_rad, z=ang_min, w=ang_max
    Float4 color_keys[kMaxCurveKeys]{};
    Float4 color_times{0.0f, 0.35f, 0.72f, 1.0f};
    Float4 size_keys{0.16f, 0.28f, 0.18f, 0.04f};
    Float4 size_times{0.0f, 0.25f, 0.70f, 1.0f};
    Float4 sub_color_start{1.0f, 0.88f, 0.42f, 1.0f};
    Float4 sub_color_end{1.0f, 0.22f, 0.02f, 0.0f};
    Float4 sub_speed_life{1.2f, 3.0f, 0.25f, 0.55f};         // x=spd_min, y=spd_max, z=life_min, w=life_max
    Float4 sub_size_grav_drag{0.10f, 0.01f, 0.6f, 0.4f};     // x=size_s, y=size_e, z=grav_scale, w=drag
    Float4 rot_col0{1.0f, 0.0f, 0.0f, 0.0f};                 // emitter rotation basis col 0
    Float4 rot_col1{0.0f, 1.0f, 0.0f, 0.0f};                 // emitter rotation basis col 1
    Float4 rot_col2{0.0f, 0.0f, 1.0f, 0.0f};                 // emitter rotation basis col 2
    uint32_t base_slot = 0u;
    uint32_t parent_cap = 0u;
    uint32_t sub_slots = 0u;
    uint32_t ring_cursor = 0u;
    uint32_t spawn_count = 0u;
    uint32_t base_seed = 1337u;
    uint32_t total_spawned_lo = 0u;
    uint32_t tick_index = 0u;
    uint32_t shape = 0u;
    uint32_t space_local = 0u;
    uint32_t color_key_count = 4u;
    uint32_t size_key_count = 4u;
    uint32_t sub_trigger = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuEmitterSimParams) == 384);
static_assert(std::is_trivially_copyable_v<GpuEmitterSimParams>);

} // namespace stratum::particles
