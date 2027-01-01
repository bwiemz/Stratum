#pragma once

// Rules of the player-controlled mode: movement, camera, combat and objectives.
//
// One call to PlayerMode::tick() advances one fixed simulation tick. The result depends only on the input and on the
// previous state, so a test can play the game without a window and a recorded session plays back the same way.
// Nothing in here renders, reads a device or uses random numbers.

#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/save_game.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numbers>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace frontiers {

using stratum::Vec3;
using stratum::WorldCoord3;

// What the player does during one tick, whichever device it comes from.
struct PlayerInput {
    float right = 0.0f;   // -1 to 1, relative to the camera
    float forward = 0.0f; // -1 to 1, relative to the camera
    float turn = 0.0f;    // camera rotation in radians, positive to the right
    float tilt = 0.0f;    // camera rotation in radians, positive upwards
    bool sprint = false;  // held; all others are true only in the tick of the key press
    bool jump = false;
    bool dodge = false;
    bool light = false;
    bool heavy = false;
    bool parry = false;
    bool interact = false;
};

// What the rules need to know about the world. The game connects it to the terrain, physics and destruction systems.
struct PlayerWorld {
    std::function<double(double x, double z)> ground_y;
    // Moves the hero or a raider and returns where they end up, for example in front of a wall. Optional.
    std::function<WorldCoord3(const WorldCoord3& from, const WorldCoord3& to)> slide;
    // True if nothing solid is between two points. Nobody strikes through a wall. Optional.
    std::function<bool(const WorldCoord3& a, const WorldCoord3& b)> clear;
    // Hits the gate. Returns true once there is a way through. Optional.
    std::function<bool()> strike_gate;
    WorldCoord3 river{};
    WorldCoord3 gate{};
    WorldCoord3 shrine{};
};

enum class Objective : uint8_t { CrossRiver = 0, BreachGate, DefeatCaptain, ActivateShrine, Done };
enum class Action : uint8_t { None = 0, Light, Heavy, Dodge, Parry, Stunned };
enum class EnemyState : uint8_t { Idle = 0, Chase, Windup, Recover, Stagger, Return, Dead };

enum class PlayerEvent : uint8_t {
    Jumped,
    Landed,
    Swing,
    LightHit,
    HeavyHit,
    Riposte,
    GateStruck,
    GateBreached,
    Dodged,
    AttackEvaded,
    Parried,
    HitTaken,
    EnemyWindup,
    EnemyDefeated,
    CaptainDefeated,
    RiverCrossed,
    ShrineSealed,
    ShrineActivated,
    Died,
    Respawned,
};

struct Enemy {
    WorldCoord3 pos{};
    WorldCoord3 home{};
    float yaw = 0.0f;
    float hp = 0.0f;
    float max_hp = 0.0f;
    float timer = 0.0f;
    uint32_t attacks = 0u; // attacks started, which selects the captain's next one
    EnemyState state = EnemyState::Idle;
    bool captain = false;

    [[nodiscard]] bool alive() const noexcept { return state != EnemyState::Dead; }
};

namespace rules {
inline constexpr float kWalkSpeed = 5.5f;
inline constexpr float kSprintSpeed = 12.0f;
inline constexpr float kDodgeSpeed = 12.0f;
inline constexpr float kGroundAccel = 45.0f;
inline constexpr float kAirAccel = 12.0f;
inline constexpr float kJumpSpeed = 7.0f;
inline constexpr float kGravity = 20.0f;

inline constexpr float kMaxHp = 100.0f;
inline constexpr float kMaxStamina = 100.0f;
inline constexpr float kHpRegen = 6.0f; // per second, after a while without a hit
inline constexpr float kHpRegenDelay = 6.0f;
inline constexpr float kStaminaRegen = 28.0f;
inline constexpr float kStaminaRegenDelay = 0.6f;
inline constexpr float kHeavyCost = 20.0f;
inline constexpr float kDodgeCost = 22.0f;

inline constexpr float kLightTime = 0.40f;
inline constexpr float kLightHitAt = 0.14f;
inline constexpr float kLightRange = 2.6f;
inline constexpr float kHeavyTime = 0.80f;
inline constexpr float kHeavyHitAt = 0.38f;
inline constexpr float kHeavyRange = 3.0f;
inline constexpr float kGateRange = 6.0f;
inline constexpr float kSwingHalfArc = 1.05f; // 60 degrees to either side
inline constexpr float kComboReset = 0.8f;
inline constexpr float kDodgeTime = 0.38f;
inline constexpr float kDodgeSafeFrom = 0.03f;
inline constexpr float kDodgeSafeTo = 0.32f;
inline constexpr float kParryTime = 0.45f;
inline constexpr float kParryWindow = 0.22f;
inline constexpr float kParryHalfArc = 1.75f;
inline constexpr float kStunTime = 0.25f;
inline constexpr float kQueueTime = 0.20f; // a key pressed this shortly before an action ends still counts
inline constexpr float kStaggerTime = 1.6f;
inline constexpr float kRiposteFactor = 2.5f;

inline constexpr uint32_t kMaxAttackers = 2u;
inline constexpr float kAttackSpacing = 0.45f;
inline constexpr float kEnemySpacing = 1.3f;
inline constexpr float kLeash = 40.0f;
inline constexpr float kHitArc = 0.9f;

inline constexpr double kRiverRadius = 30.0;
inline constexpr double kGateRadius = 9.0;
inline constexpr double kStrikeHeight = 1.0; // above the ground
inline constexpr double kShrineRadius = 4.0;
inline constexpr float kRespawnDelay = 2.5f;

inline constexpr float kMaxTiltUp = 0.45f;
inline constexpr float kMaxTiltDown = -1.1f;
inline constexpr float kCameraDistance = 6.0f;
inline constexpr float kCameraHeight = 1.9f;
inline constexpr float kCameraShoulder = 1.1f; // to the right of the hero
inline constexpr double kCameraClearance = 0.4;
} // namespace rules

[[nodiscard]] inline float wrap_angle(float a) noexcept {
    constexpr float kPi = std::numbers::pi_v<float>;
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

[[nodiscard]] inline double distance_xz(const WorldCoord3& a, const WorldCoord3& b) noexcept {
    const double dx = a.x - b.x;
    const double dz = a.z - b.z;
    return std::sqrt(dx * dx + dz * dz);
}

// Direction from a to b around the vertical axis. An entity turned by this angle has its +Z side towards b.
[[nodiscard]] inline float yaw_towards(const WorldCoord3& a, const WorldCoord3& b) noexcept {
    return static_cast<float>(std::atan2(b.x - a.x, b.z - a.z));
}

class PlayerMode {
public:
    PlayerMode(PlayerWorld world, const WorldCoord3& start, float view_yaw)
        : world_(std::move(world)), pos_(start), checkpoint_(start), facing_(view_yaw), view_yaw_(view_yaw) {
        pos_ = walk(start, start);
        checkpoint_ = pos_;
    }

    void add_enemy(const WorldCoord3& home, bool captain) {
        Enemy e{};
        e.home = walk(home, home);
        e.pos = e.home;
        e.max_hp = captain ? 220.0f : 60.0f;
        e.hp = e.max_hp;
        e.captain = captain;
        enemies_.push_back(e);
    }

    void tick(const PlayerInput& in, float dt) {
        events_.clear();
        turn_camera(in);
        if (hp_ <= 0.0f) {
            wait_for_respawn(dt);
        } else {
            play_time_ += dt;
            choose_action(in, dt);
            move_hero(in, dt);
            resolve_hero_hits();
            update_objectives(in);
            recover(dt);
        }
        for (size_t i = 0u; i < enemies_.size(); ++i) {
            step_enemy(i, dt);
        }
        attack_spacing_ = std::max(0.0f, attack_spacing_ - dt);
    }

    [[nodiscard]] const std::vector<PlayerEvent>& events() const noexcept { return events_; }
    [[nodiscard]] bool had(PlayerEvent e) const noexcept { return std::ranges::find(events_, e) != events_.end(); }
    [[nodiscard]] const std::vector<Enemy>& enemies() const noexcept { return enemies_; }
    [[nodiscard]] const WorldCoord3& position() const noexcept { return pos_; }
    [[nodiscard]] const WorldCoord3& checkpoint() const noexcept { return checkpoint_; }
    [[nodiscard]] float facing() const noexcept { return facing_; }
    [[nodiscard]] float view_yaw() const noexcept { return view_yaw_; }
    [[nodiscard]] float speed() const noexcept { return std::sqrt(vx_ * vx_ + vz_ * vz_); }
    [[nodiscard]] bool grounded() const noexcept { return grounded_; }
    [[nodiscard]] float hp() const noexcept { return hp_; }
    [[nodiscard]] float stamina() const noexcept { return stamina_; }
    [[nodiscard]] Action action() const noexcept { return action_; }
    [[nodiscard]] float action_time() const noexcept { return action_time_; }
    [[nodiscard]] uint32_t deaths() const noexcept { return deaths_; }
    [[nodiscard]] float play_time() const noexcept { return play_time_; }
    [[nodiscard]] bool river_crossed() const noexcept { return river_crossed_; }
    [[nodiscard]] bool gate_open() const noexcept { return gate_open_; }
    [[nodiscard]] bool shrine_active() const noexcept { return shrine_active_; }
    [[nodiscard]] bool victory() const noexcept { return shrine_active_; }

    [[nodiscard]] bool captain_defeated() const noexcept {
        return std::ranges::none_of(enemies_, [](const Enemy& e) { return e.captain && e.alive(); });
    }

    // The next thing to do. The gate, the captain and the shrine are required; the river is only on the way.
    [[nodiscard]] Objective objective() const noexcept {
        if (shrine_active_) return Objective::Done;
        if (gate_open_) return captain_defeated() ? Objective::ActivateShrine : Objective::DefeatCaptain;
        return river_crossed_ ? Objective::BreachGate : Objective::CrossRiver;
    }

    [[nodiscard]] static std::string_view text_for(Objective o) noexcept {
        switch (o) {
            case Objective::CrossRiver: return "Follow the valley to the river crossing";
            case Objective::BreachGate: return "Smash the barricade with a heavy attack";
            case Objective::DefeatCaptain: return "Defeat the raider captain";
            case Objective::ActivateShrine: return "Activate the shrine";
            case Objective::Done: return "The shrine is awake. The frontier is safe";
        }
        return "";
    }

    [[nodiscard]] WorldCoord3 objective_position() const noexcept {
        switch (objective()) {
            case Objective::CrossRiver: return world_.river;
            case Objective::BreachGate: return world_.gate;
            case Objective::DefeatCaptain:
                for (const Enemy& e : enemies_) {
                    if (e.captain) return e.pos;
                }
                break;
            case Objective::ActivateShrine:
            case Objective::Done: break;
        }
        return world_.shrine;
    }

    [[nodiscard]] WorldCoord3 camera_head() const noexcept {
        return WorldCoord3(pos_.x, pos_.y + static_cast<double>(rules::kCameraHeight), pos_.z);
    }

    // Beside the hero's right shoulder, so that the hero does not hide what is ahead.
    [[nodiscard]] WorldCoord3 camera_target() const noexcept {
        const double side = static_cast<double>(rules::kCameraShoulder);
        WorldCoord3 p = camera_head();
        p.x -= static_cast<double>(std::cos(view_yaw_)) * side;
        p.z += static_cast<double>(std::sin(view_yaw_)) * side;
        return p;
    }

    // Behind the hero along the view direction, and never below the ground.
    [[nodiscard]] WorldCoord3 camera_eye() const {
        const double flat = static_cast<double>(rules::kCameraDistance * std::cos(view_tilt_));
        WorldCoord3 eye = camera_target();
        eye.x -= static_cast<double>(std::sin(view_yaw_)) * flat;
        eye.z -= static_cast<double>(std::cos(view_yaw_)) * flat;
        eye.y -= static_cast<double>(rules::kCameraDistance * std::sin(view_tilt_));
        eye.y = std::max(eye.y, world_.ground_y(eye.x, eye.z) + rules::kCameraClearance);
        return eye;
    }

    // True if somebody at one place can strike somebody at the other, as far as the surroundings are concerned.
    [[nodiscard]] bool clear_between(const WorldCoord3& a, const WorldCoord3& b) const {
        return !world_.clear || world_.clear(WorldCoord3(a.x, a.y + rules::kStrikeHeight, a.z),
                                             WorldCoord3(b.x, b.y + rules::kStrikeHeight, b.z));
    }

    // Where someone ends up who walks from one place to another: on the ground, and not inside an obstacle.
    [[nodiscard]] WorldCoord3 walk(const WorldCoord3& from, const WorldCoord3& to) const {
        const WorldCoord3 p = world_.slide ? world_.slide(from, to) : to;
        return WorldCoord3(p.x, world_.ground_y(p.x, p.z), p.z);
    }

    // Writes the whole state, so that a loaded game continues exactly where it was saved.
    void save(stratum::scene::SaveCustomBag& bag) const {
        visit_state(*this, [&](const std::string& key, const auto& value) {
            using T = std::remove_cvref_t<decltype(value)>;
            if constexpr (std::is_same_v<T, bool>) {
                bag.set_bool(key, value);
            } else if constexpr (std::is_enum_v<T> || std::is_integral_v<T>) {
                bag.set_int(key, static_cast<int64_t>(value));
            } else {
                bag.set_double(key, static_cast<double>(value));
            }
        });
        bag.set_int("player.enemies", static_cast<int64_t>(enemies_.size()));
    }

    // Returns false, and changes nothing, if the save is from another mode or has another number of enemies.
    [[nodiscard]] bool load(const stratum::scene::SaveCustomBag& bag) {
        if (bag.get_int("player.enemies") != static_cast<int64_t>(enemies_.size())) return false;
        PlayerMode loaded = *this;
        bool complete = true;
        visit_state(loaded, [&](const std::string& key, auto& value) {
            using T = std::remove_cvref_t<decltype(value)>;
            if constexpr (std::is_same_v<T, bool>) {
                const auto v = bag.get_bool(key);
                if (v) value = *v;
                complete = complete && v.has_value();
            } else if constexpr (std::is_enum_v<T> || std::is_integral_v<T>) {
                const auto v = bag.get_int(key);
                if (v) value = static_cast<T>(*v);
                complete = complete && v.has_value();
            } else {
                const auto v = bag.get_double(key);
                if (v) value = static_cast<T>(*v);
                complete = complete && v.has_value();
            }
        });
        if (!complete) return false;
        loaded.events_.clear();
        *this = std::move(loaded);
        return true;
    }

    [[nodiscard]] uint64_t state_hash() const {
        uint64_t h = 14695981039346656037ULL;
        visit_state(*this, [&](const std::string&, const auto& value) {
            using T = std::remove_cvref_t<decltype(value)>;
            uint64_t bits = 0u;
            if constexpr (std::is_floating_point_v<T>) {
                bits = std::bit_cast<uint64_t>(static_cast<double>(value));
            } else {
                bits = static_cast<uint64_t>(value);
            }
            for (int i = 0; i < 8; ++i) {
                h = (h ^ ((bits >> (8 * i)) & 0xFFu)) * 1099511628211ULL;
            }
        });
        return h;
    }

private:
    // Every value that the rules change. Saving, loading and hashing all use this list.
    template <typename Self, typename Visit>
    static void visit_state(Self& s, Visit&& visit) {
        const auto point = [&](const std::string& key, auto& p) {
            visit(key + ".x", p.x);
            visit(key + ".y", p.y);
            visit(key + ".z", p.z);
        };
        point("player.pos", s.pos_);
        point("player.checkpoint", s.checkpoint_);
        visit("player.vx", s.vx_);
        visit("player.vy", s.vy_);
        visit("player.vz", s.vz_);
        visit("player.facing", s.facing_);
        visit("player.view_yaw", s.view_yaw_);
        visit("player.view_tilt", s.view_tilt_);
        visit("player.hp", s.hp_);
        visit("player.stamina", s.stamina_);
        visit("player.since_hit", s.since_hit_);
        visit("player.since_effort", s.since_effort_);
        visit("player.action", s.action_);
        visit("player.action_time", s.action_time_);
        visit("player.queued", s.queued_);
        visit("player.queued_time", s.queued_time_);
        visit("player.combo", s.combo_);
        visit("player.combo_time", s.combo_time_);
        visit("player.respawn_time", s.respawn_time_);
        visit("player.attack_spacing", s.attack_spacing_);
        visit("player.play_time", s.play_time_);
        visit("player.deaths", s.deaths_);
        visit("player.hit_done", s.hit_done_);
        visit("player.grounded", s.grounded_);
        visit("player.river_crossed", s.river_crossed_);
        visit("player.gate_open", s.gate_open_);
        visit("player.shrine_active", s.shrine_active_);
        for (size_t i = 0u; i < s.enemies_.size(); ++i) {
            auto& e = s.enemies_[i];
            const std::string key = "player.enemy" + std::to_string(i);
            point(key + ".pos", e.pos);
            visit(key + ".yaw", e.yaw);
            visit(key + ".hp", e.hp);
            visit(key + ".timer", e.timer);
            visit(key + ".attacks", e.attacks);
            visit(key + ".state", e.state);
        }
    }

    void emit(PlayerEvent e) { events_.push_back(e); }


    void turn_camera(const PlayerInput& in) noexcept {
        view_yaw_ = wrap_angle(view_yaw_ - in.turn);
        view_tilt_ = std::clamp(view_tilt_ + in.tilt, rules::kMaxTiltDown, rules::kMaxTiltUp);
    }

    // Horizontal direction the stick or keys ask for, in world axes. Its length is at most 1.
    [[nodiscard]] Vec3 wanted_direction(const PlayerInput& in) const noexcept {
        const float s = std::sin(view_yaw_);
        const float c = std::cos(view_yaw_);
        Vec3 d(s * in.forward - c * in.right, 0.0f, c * in.forward + s * in.right);
        const float len = d.length();
        return len > 1.0f ? d / len : d;
    }

    [[nodiscard]] static float duration(Action a) noexcept {
        switch (a) {
            case Action::None: return 0.0f;
            case Action::Light: return rules::kLightTime;
            case Action::Heavy: return rules::kHeavyTime;
            case Action::Dodge: return rules::kDodgeTime;
            case Action::Parry: return rules::kParryTime;
            case Action::Stunned: return rules::kStunTime;
        }
        return 0.0f;
    }

    void choose_action(const PlayerInput& in, float dt) {
        queued_time_ = std::max(0.0f, queued_time_ - dt);
        if (queued_time_ <= 0.0f) queued_ = Action::None;
        const Action pressed = in.dodge   ? Action::Dodge
                               : in.parry ? Action::Parry
                               : in.heavy ? Action::Heavy
                               : in.light ? Action::Light
                                          : Action::None;
        if (pressed != Action::None) {
            queued_ = pressed;
            queued_time_ = rules::kQueueTime;
        }
        if (action_ != Action::None) {
            action_time_ += dt;
            if (action_time_ < duration(action_)) return;
            action_ = Action::None;
        }
        combo_time_ += dt;
        if (queued_ == Action::None || !grounded_) return;
        const float cost = queued_ == Action::Heavy   ? rules::kHeavyCost
                           : queued_ == Action::Dodge ? rules::kDodgeCost
                                                      : 0.0f;
        if (stamina_ < cost) return;
        start_action(std::exchange(queued_, Action::None), in);
        if (cost > 0.0f) {
            stamina_ -= cost;
            since_effort_ = 0.0f;
        }
    }

    void start_action(Action a, const PlayerInput& in) {
        action_ = a;
        action_time_ = 0.0f;
        hit_done_ = false;
        const Vec3 dir = wanted_direction(in);
        const bool moving = dir.length() > 0.1f;
        if (a == Action::Dodge) {
            if (moving) facing_ = std::atan2(dir.x, dir.z);
            const float sign = moving ? 1.0f : -1.0f; // without a direction, step back
            vx_ = std::sin(facing_) * rules::kDodgeSpeed * sign;
            vz_ = std::cos(facing_) * rules::kDodgeSpeed * sign;
            emit(PlayerEvent::Dodged);
            return;
        }
        if (moving) facing_ = std::atan2(dir.x, dir.z);
        else facing_ = view_yaw_;
        if (const Enemy* e = target_near(facing_)) facing_ = yaw_towards(pos_, e->pos);
        if (a == Action::Light) {
            combo_ = combo_time_ <= rules::kComboReset ? (combo_ + 1u) % 3u : 0u;
            combo_time_ = 0.0f;
        }
        if (a != Action::Parry) emit(PlayerEvent::Swing);
    }

    // The closest living enemy within reach of a step, in front of the given direction.
    [[nodiscard]] const Enemy* target_near(float yaw) const {
        const Enemy* best = nullptr;
        double best_d = 4.5;
        for (const Enemy& e : enemies_) {
            const double d = distance_xz(pos_, e.pos);
            if (!e.alive() || d >= best_d) continue;
            if (std::abs(wrap_angle(yaw_towards(pos_, e.pos) - yaw)) > std::numbers::pi_v<float> * 0.5f) continue;
            if (!clear_between(pos_, e.pos)) continue;
            best = &e;
            best_d = d;
        }
        return best;
    }

    void move_hero(const PlayerInput& in, float dt) {
        const Vec3 dir = wanted_direction(in);
        if (action_ != Action::Dodge) {
            const float top = action_ == Action::None ? (in.sprint ? rules::kSprintSpeed : rules::kWalkSpeed)
                              : action_ == Action::Light ? 2.0f
                                                         : 0.0f;
            const float step = (grounded_ ? rules::kGroundAccel : rules::kAirAccel) * dt;
            const float ex = dir.x * top - vx_;
            const float ez = dir.z * top - vz_;
            const float err = std::sqrt(ex * ex + ez * ez);
            const float k = err > step ? step / err : 1.0f;
            vx_ += ex * k;
            vz_ += ez * k;
            if (action_ == Action::None && dir.length() > 0.1f) {
                const float diff = wrap_angle(std::atan2(dir.x, dir.z) - facing_);
                facing_ = wrap_angle(facing_ + std::clamp(diff, -12.0f * dt, 12.0f * dt));
            }
        }
        if (in.jump && grounded_ && action_ == Action::None) {
            vy_ = rules::kJumpSpeed;
            grounded_ = false;
            emit(PlayerEvent::Jumped);
        }
        WorldCoord3 next(pos_.x + static_cast<double>(vx_ * dt), pos_.y, pos_.z + static_cast<double>(vz_ * dt));
        if (world_.slide) {
            const WorldCoord3 reached = world_.slide(pos_, next);
            next.x = reached.x;
            next.z = reached.z;
        }
        const double ground = world_.ground_y(next.x, next.z);
        if (grounded_) {
            next.y = ground;
        } else {
            vy_ -= rules::kGravity * dt;
            next.y = pos_.y + static_cast<double>(vy_ * dt);
            if (next.y <= ground) {
                next.y = ground;
                vy_ = 0.0f;
                grounded_ = true;
                emit(PlayerEvent::Landed);
            }
        }
        pos_ = next;
    }

    void resolve_hero_hits() {
        const bool light = action_ == Action::Light;
        if (hit_done_ || (!light && action_ != Action::Heavy)) return;
        if (action_time_ < (light ? rules::kLightHitAt : rules::kHeavyHitAt)) return;
        hit_done_ = true;
        const float damage = light ? (combo_ == 2u ? 28.0f : 18.0f) : 45.0f;
        const double range = static_cast<double>(light ? rules::kLightRange : rules::kHeavyRange);
        for (Enemy& e : enemies_) {
            if (!e.alive() || distance_xz(pos_, e.pos) > range) continue;
            if (std::abs(wrap_angle(yaw_towards(pos_, e.pos) - facing_)) > rules::kSwingHalfArc) continue;
            if (!clear_between(pos_, e.pos)) continue;
            const bool riposte = e.state == EnemyState::Stagger;
            e.hp -= riposte ? damage * rules::kRiposteFactor : damage;
            emit(riposte ? PlayerEvent::Riposte : light ? PlayerEvent::LightHit : PlayerEvent::HeavyHit);
            if (e.hp <= 0.0f) {
                e.hp = 0.0f;
                e.state = EnemyState::Dead;
                emit(e.captain ? PlayerEvent::CaptainDefeated : PlayerEvent::EnemyDefeated);
            } else if (!light && !e.captain) {
                set_state(e, EnemyState::Recover, 0.7f); // a heavy hit interrupts raiders, but not the captain
            }
        }
        if (!light && !gate_open_ && distance_xz(pos_, world_.gate) <= static_cast<double>(rules::kGateRange) &&
            std::abs(wrap_angle(yaw_towards(pos_, world_.gate) - facing_)) <= rules::kSwingHalfArc) {
            emit(PlayerEvent::GateStruck);
            if (!world_.strike_gate || world_.strike_gate()) {
                gate_open_ = true;
                emit(PlayerEvent::GateBreached);
            }
        }
    }

    void update_objectives(const PlayerInput& in) {
        if (!river_crossed_ && distance_xz(pos_, world_.river) <= rules::kRiverRadius) {
            river_crossed_ = true;
            checkpoint_ = pos_;
            emit(PlayerEvent::RiverCrossed);
        }
        if (gate_open_ && distance_xz(checkpoint_, world_.gate) > rules::kGateRadius &&
            distance_xz(pos_, world_.gate) <= rules::kGateRadius) {
            checkpoint_ = pos_;
        }
        if (in.interact && !shrine_active_ && distance_xz(pos_, world_.shrine) <= rules::kShrineRadius) {
            if (gate_open_ && captain_defeated()) {
                shrine_active_ = true;
                emit(PlayerEvent::ShrineActivated);
            } else {
                emit(PlayerEvent::ShrineSealed);
            }
        }
    }

    void recover(float dt) noexcept {
        since_hit_ += dt;
        since_effort_ += dt;
        if (since_hit_ > rules::kHpRegenDelay) hp_ = std::min(rules::kMaxHp, hp_ + rules::kHpRegen * dt);
        if (since_effort_ > rules::kStaminaRegenDelay) {
            stamina_ = std::min(rules::kMaxStamina, stamina_ + rules::kStaminaRegen * dt);
        }
    }

    void wait_for_respawn(float dt) {
        respawn_time_ += dt;
        if (respawn_time_ < rules::kRespawnDelay) return;
        pos_ = checkpoint_;
        pos_.y = world_.ground_y(pos_.x, pos_.z);
        vx_ = vy_ = vz_ = 0.0f;
        grounded_ = true;
        hp_ = rules::kMaxHp;
        stamina_ = rules::kMaxStamina;
        action_ = Action::None;
        queued_ = Action::None;
        respawn_time_ = 0.0f;
        for (Enemy& e : enemies_) { // defeated raiders stay defeated, the others start over
            if (!e.alive()) continue;
            e.pos = e.home;
            e.hp = e.max_hp;
            set_state(e, EnemyState::Idle, 0.0f);
        }
        emit(PlayerEvent::Respawned);
    }

    static void set_state(Enemy& e, EnemyState s, float time) noexcept {
        e.state = s;
        e.timer = time;
    }

    struct Attack {
        float windup = 0.55f;
        float damage = 10.0f;
        float recover = 0.9f;
    };

    // Raiders have one attack. The captain's every third one is slower and much stronger.
    [[nodiscard]] static Attack attack_of(const Enemy& e) noexcept {
        if (!e.captain) return Attack{};
        return e.attacks % 3u == 0u ? Attack{1.1f, 34.0f, 1.1f} : Attack{0.75f, 22.0f, 0.8f};
    }

    void step_enemy(size_t index, float dt) {
        Enemy& e = enemies_[index];
        if (!e.alive()) return;
        const double d = distance_xz(e.pos, pos_);
        const double reach = e.captain ? 2.4 : 1.9;
        const float speed = e.captain ? 3.4f : 3.8f;
        const bool hero_alive = hp_ > 0.0f;
        switch (e.state) {
            case EnemyState::Idle:
                if (hero_alive && d < (e.captain ? 18.0 : 14.0)) set_state(e, EnemyState::Chase, 0.0f);
                break;
            case EnemyState::Chase:
                if (!hero_alive || distance_xz(e.pos, e.home) > static_cast<double>(rules::kLeash)) {
                    set_state(e, EnemyState::Return, 0.0f);
                    break;
                }
                e.yaw = yaw_towards(e.pos, pos_);
                if (d > reach || !clear_between(e.pos, pos_)) {
                    walk_enemy(index, speed * dt);
                } else if (attack_spacing_ <= 0.0f && attackers() < rules::kMaxAttackers) {
                    ++e.attacks;
                    set_state(e, EnemyState::Windup, attack_of(e).windup);
                    attack_spacing_ = rules::kAttackSpacing;
                    emit(PlayerEvent::EnemyWindup);
                }
                break;
            case EnemyState::Windup:
                e.timer -= dt;
                if (e.timer <= 0.0f) {
                    const Attack a = attack_of(e);
                    set_state(e, EnemyState::Recover, a.recover);
                    if (hero_alive && d <= reach + 0.7 &&
                        std::abs(wrap_angle(yaw_towards(e.pos, pos_) - e.yaw)) <= rules::kHitArc &&
                        clear_between(e.pos, pos_)) {
                        strike_hero(e, a.damage);
                    }
                }
                break;
            case EnemyState::Recover:
            case EnemyState::Stagger:
                e.timer -= dt;
                if (e.timer <= 0.0f) set_state(e, EnemyState::Chase, 0.0f);
                break;
            case EnemyState::Return:
                e.yaw = yaw_towards(e.pos, e.home);
                if (distance_xz(e.pos, e.home) > 0.5) {
                    walk_enemy(index, speed * dt);
                } else {
                    e.hp = e.max_hp;
                    set_state(e, EnemyState::Idle, 0.0f);
                }
                break;
            case EnemyState::Dead: break;
        }
    }

    // Moves one enemy along its direction and keeps it from standing inside another one.
    void walk_enemy(size_t index, float step) {
        Enemy& e = enemies_[index];
        double x = e.pos.x + static_cast<double>(std::sin(e.yaw) * step);
        double z = e.pos.z + static_cast<double>(std::cos(e.yaw) * step);
        constexpr double kSpacing = static_cast<double>(rules::kEnemySpacing);
        for (size_t i = 0u; i < enemies_.size(); ++i) {
            const Enemy& o = enemies_[i];
            if (i == index || !o.alive()) continue;
            const double dx = x - o.pos.x;
            const double dz = z - o.pos.z;
            const double d = std::sqrt(dx * dx + dz * dz);
            if (d < 1e-3) {
                x += i < index ? kSpacing : -kSpacing;
            } else if (d < kSpacing) {
                x = o.pos.x + dx / d * kSpacing;
                z = o.pos.z + dz / d * kSpacing;
            }
        }
        e.pos = walk(e.pos, WorldCoord3(x, e.pos.y, z));
    }

    [[nodiscard]] uint32_t attackers() const noexcept {
        return static_cast<uint32_t>(
            std::ranges::count_if(enemies_, [](const Enemy& e) { return e.state == EnemyState::Windup; }));
    }

    void strike_hero(Enemy& e, float damage) {
        if (action_ == Action::Dodge && action_time_ >= rules::kDodgeSafeFrom && action_time_ <= rules::kDodgeSafeTo) {
            emit(PlayerEvent::AttackEvaded);
            return;
        }
        if (action_ == Action::Parry && action_time_ <= rules::kParryWindow &&
            std::abs(wrap_angle(yaw_towards(pos_, e.pos) - facing_)) <= rules::kParryHalfArc) {
            set_state(e, EnemyState::Stagger, rules::kStaggerTime);
            action_ = Action::None; // free to strike back at once
            emit(PlayerEvent::Parried);
            return;
        }
        hp_ -= damage;
        since_hit_ = 0.0f;
        emit(PlayerEvent::HitTaken);
        if (hp_ <= 0.0f) {
            hp_ = 0.0f;
            ++deaths_;
            respawn_time_ = 0.0f;
            vx_ = vz_ = 0.0f;
            emit(PlayerEvent::Died);
            return;
        }
        action_ = Action::Stunned;
        action_time_ = 0.0f;
        hit_done_ = true;
    }

    PlayerWorld world_{};
    std::vector<Enemy> enemies_;
    std::vector<PlayerEvent> events_;

    WorldCoord3 pos_{};
    WorldCoord3 checkpoint_{};
    float vx_ = 0.0f;
    float vy_ = 0.0f;
    float vz_ = 0.0f;
    float facing_ = 0.0f;
    float view_yaw_ = 0.0f;
    float view_tilt_ = -0.25f;
    float hp_ = rules::kMaxHp;
    float stamina_ = rules::kMaxStamina;
    float since_hit_ = 0.0f;
    float since_effort_ = 0.0f;
    Action action_ = Action::None;
    float action_time_ = 0.0f;
    Action queued_ = Action::None;
    float queued_time_ = 0.0f;
    uint32_t combo_ = 0u;
    float combo_time_ = rules::kComboReset * 2.0f;
    float respawn_time_ = 0.0f;
    float attack_spacing_ = 0.0f;
    float play_time_ = 0.0f;
    uint32_t deaths_ = 0u;
    bool hit_done_ = false;
    bool grounded_ = true;
    bool river_crossed_ = false;
    bool gate_open_ = false;
    bool shrine_active_ = false;
};

} // namespace frontiers
