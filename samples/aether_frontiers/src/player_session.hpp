#pragma once

// Runs the player-controlled mode inside the engine: feeds the controls to the rules, shows their state with the
// entities of the scene, and handles the pause menu, saving and loading.

#include "player_bot.hpp"
#include "player_controls.hpp"
#include "player_hud.hpp"
#include "player_mode.hpp"

#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/log.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/save_game.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace frontiers {

class PlayerSession {
public:
    struct Config {
        std::filesystem::path save_path;
        std::vector<std::string> raiders; // entity names, in the order of the enemies after the captain
        std::function<double(const WorldCoord3& target, const WorldCoord3& eye)> camera_reach; // 0 to 1
        // Values of the game around the rules that belong in a save, too.
        std::function<stratum::scene::SaveCustomBag()> pack;
        std::function<void(const stratum::scene::SaveCustomBag&)> unpack;
        bool bot = false;       // a test player operates the controls
        bool test_menu = false; // it also pauses, saves and loads once
        bool replay = false;    // recorded or played back, which needs one unbroken game without loading
    };

    PlayerSession(stratum::runtime::EngineRuntime& rt, PlayerMode mode, Config config)
        : rt_(rt), mode_(std::move(mode)), config_(std::move(config)) {
        PlayerControls::bind(rt_.input());
        if (rt_.ui_context() != nullptr) {
            hud_.build(rt_.ui(), PlayerHud::MenuActions{
                                     .resume = [this] { request_ = Request::Resume; },
                                     .save = [this] { request_ = Request::Save; },
                                     .load = [this] { request_ = Request::Load; },
                                     .quit = [this] { rt_.request_quit(); },
                                 });
            hud_.say("Press Esc for the controls", 8.0f);
        }
        find_entities();
    }

    PlayerSession(const PlayerSession&) = delete;
    PlayerSession& operator=(const PlayerSession&) = delete;

    [[nodiscard]] const PlayerMode& mode() const noexcept { return mode_; }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }
    [[nodiscard]] bool menu_tested() const noexcept { return menu_step_ == kMenuTestDone; }

    // Name of the entity that shows the weapon of a character.
    [[nodiscard]] static std::string blade_name(std::string_view owner) { return std::string(owner) + "_Blade"; }

    // Once per rendered frame, before the simulation reads the input.
    void on_frame_input(float frame_dt) {
        stratum::platform::InputSystem& in = rt_.input();
        if (config_.bot) play_with_bot(in);
        controls_.add_gamepad(in, frame_dt);
        if (in.just_key_pressed(stratum::platform::scancode::kEscape)) set_paused(!rt_.clock().is_paused());
        if (rt_.clock().is_paused()) hud_.keep_menu_focus();
#if !defined(STRATUM_NO_VULKAN)
        rt_.window().set_mouse_captured(!rt_.clock().is_paused());
#endif
    }

    // Advances the rules by one tick. The caller then moves the world origin if needed and calls show().
    void tick(float dt) { mode_.tick(PlayerControls::read(rt_.input_buffer()), dt); }

    void show(float dt) {
        show_hero();
        show_companion(dt);
        for (size_t i = 0u; i < mode_.enemies().size() && i < enemies_.size(); ++i) show_enemy(i);
        show_effects();
        show_camera();
        hud_.update(mode_, dt);
    }

    // What the menu asked for. Runs between frames, because loading replaces the whole scene.
    void after_frame() {
        switch (std::exchange(request_, Request::None)) {
            case Request::None: break;
            case Request::Resume: set_paused(false); break;
            case Request::Save: hud_.menu_note(save()); break;
            case Request::Load: load(); break;
        }
    }

private:
    enum class Request : uint8_t { None, Resume, Save, Load };

    struct Character {
        stratum::ecs::Entity body = stratum::ecs::Entity::null();
        stratum::ecs::Entity blade = stratum::ecs::Entity::null();
        float glow = 0.0f; // emission of the material while nothing happens
    };

    // Where the blade is, relative to its owner. Angles are in radians.
    struct BladePose {
        float side = -0.4f; // of the hand, to the left
        float height = 0.95f;
        float turn = 0.0f;  // of the tip, to the left
        float pitch = 0.6f; // of the tip, upwards
    };

    void set_paused(bool paused) {
        rt_.clock().set_paused(paused);
        rt_.input_buffer().clear(); // a click or key for the menu is not for the game
        hud_.open_menu(paused);
    }

    [[nodiscard]] std::string save() {
        stratum::scene::SaveCustomBag bag = config_.pack();
        mode_.save(bag);
        std::error_code ec;
        std::filesystem::create_directories(config_.save_path.parent_path(), ec);
        const auto written =
            rt_.save_to_slot(config_.save_path, bag, stratum::scene::SaveFormat::Binary, true);
        if (!written) stratum::log_error("AetherFrontiers", "Saving failed: {}", written.error().message);
        return written ? "Saved" : "Saving failed. The log has the details";
    }

    void load() {
        if (config_.replay) {
            hud_.menu_note("A replay cannot load a saved game");
            return;
        }
        // Loading replaces the running game, so find out first whether the file is usable.
        const auto file = stratum::scene::load_save_file_with_fallback(config_.save_path);
        if (!file) {
            hud_.menu_note("There is no saved game");
            return;
        }
        if (PlayerMode trial = mode_; !trial.load(file->data.custom_bag)) {
            hud_.menu_note("This saved game is from another version");
            return;
        }
        stratum::scene::SaveCustomBag bag;
        // The save also holds the keys of that moment. The player's fingers are where they are now.
        const stratum::platform::InputSystem held_now = rt_.input();
        const auto loaded = rt_.load_from_slot_with_fallback(config_.save_path, &bag);
        rt_.input() = held_now;
        if (!loaded) {
            stratum::log_error("AetherFrontiers", "Loading failed: {}", loaded.error().message);
            hud_.menu_note("Loading failed. The log has the details");
            return;
        }
        if (!mode_.load(bag)) {
            error_ = "The saved game changed while it was loaded";
            return;
        }
        config_.unpack(bag);
        ++loads_;
        find_entities();
        set_paused(false);
        hud_.say("Loaded");
    }

    void find_entities() {
        std::unordered_map<std::string, stratum::ecs::Entity> by_name;
        rt_.world().each<stratum::ecs::NameComponent>(
            [&](stratum::ecs::Entity e, const stratum::ecs::NameComponent& n) { by_name.emplace(n.view(), e); });
        const auto named = [&](const std::string& name) {
            const auto it = by_name.find(name);
            return it != by_name.end() ? it->second : stratum::ecs::Entity::null();
        };
        const auto character = [&](const std::string& name, float glow) {
            return Character{named(name), named(blade_name(name)), glow};
        };
        hero_ = character("HeroVanguard", 0.0f);
        companion_ = named("AgileCompanion");
        camera_ = named("FrontiersMainCam");
        effects_ = named("FrontiersCombatVfx");
        enemies_.clear();
        enemies_.push_back(character("RaiderCaptain", 0.45f));
        for (const std::string& name : config_.raiders) enemies_.push_back(character(name, 0.0f));
    }

    [[nodiscard]] stratum::Vec3 local(const WorldCoord3& p) const {
        return stratum::world_to_local(p, rt_.world_origin());
    }

    // An entity with this rotation has its +Z side towards the yaw direction, tilted upwards by the pitch.
    [[nodiscard]] static stratum::Quat direction(float yaw, float pitch) {
        return stratum::Quat::from_axis_angle(stratum::Vec3(0.0f, 1.0f, 0.0f), yaw) *
               stratum::Quat::from_axis_angle(stratum::Vec3(1.0f, 0.0f, 0.0f), -pitch);
    }

    void place(stratum::ecs::Entity e, const stratum::Vec3& position, const stratum::Quat& rotation) {
        if (auto* tf = rt_.world().get<stratum::ecs::TransformComponent>(e)) {
            tf->position = position.to_float3();
            tf->rotation = rotation;
            tf->dirty = true;
        }
    }

    // Returns the position of the tip.
    stratum::Vec3 place_blade(stratum::ecs::Entity blade, const stratum::Vec3& feet, float yaw, const BladePose& p) {
        const stratum::Vec3 left(std::cos(yaw), 0.0f, -std::sin(yaw));
        const stratum::Vec3 ahead(std::sin(yaw), 0.0f, std::cos(yaw));
        const stratum::Vec3 hand = feet + left * p.side + ahead * 0.3f + stratum::Vec3(0.0f, p.height, 0.0f);
        const stratum::Quat q = direction(yaw + p.turn, p.pitch);
        const stratum::Vec3 along = q.rotate(stratum::Vec3(0.0f, 0.0f, 1.0f));
        place(blade, hand + along * (kBladeLength * 0.5f), q);
        return hand + along * kBladeLength;
    }

    [[nodiscard]] static float progress(float t, float from, float to) noexcept {
        return std::clamp((t - from) / (to - from), 0.0f, 1.0f);
    }

    void show_hero() {
        const stratum::Vec3 feet = local(mode_.position());
        const float t = mode_.action_time();
        BladePose blade{};
        float lean = mode_.grounded() ? mode_.speed() * 0.022f : 0.1f;
        switch (mode_.action()) {
            case Action::None: break;
            case Action::Light: {
                const float s = progress(t, 0.05f, rules::kLightHitAt + 0.10f);
                blade = BladePose{-0.3f, 1.15f, -1.5f + 3.0f * s, 0.1f};
                lean = 0.18f;
                break;
            }
            case Action::Heavy: {
                const float s = progress(t, 0.24f, rules::kHeavyHitAt + 0.05f);
                blade = BladePose{-0.15f, 1.45f - 0.5f * s, 0.0f, 2.0f - 2.4f * s};
                lean = -0.15f + 0.5f * s;
                break;
            }
            case Action::Dodge: lean = 0.9f; break;
            case Action::Parry: blade = BladePose{-0.45f, 1.35f, 1.4f, 0.25f}; break;
            case Action::Stunned: lean = -0.3f; break;
        }
        if (mode_.hp() <= 0.0f) {
            lean = 1.45f;
            blade = BladePose{-0.5f, 0.1f, 0.4f, 0.0f};
        }
        place(hero_.body, feet, direction(mode_.facing(), -lean));
        blade_tip_ = place_blade(hero_.blade, feet, mode_.facing(), blade);
    }

    // Walks beside the hero, out of the camera's way. The entity's position is the only state.
    void show_companion(float dt) {
        const auto* tf = rt_.world().get<stratum::ecs::TransformComponent>(companion_);
        if (tf == nullptr) return;
        const WorldCoord3 at = stratum::local_to_world(stratum::Vec3(tf->position), rt_.world_origin());
        const double s = static_cast<double>(std::sin(mode_.view_yaw()));
        const double c = static_cast<double>(std::cos(mode_.view_yaw()));
        const WorldCoord3& hero = mode_.position();
        const WorldCoord3 wanted(hero.x + c * 2.4 + s * 1.2, hero.y, hero.z - s * 2.4 + c * 1.2);
        const double d = distance_xz(at, wanted);
        if (d < 0.6) return;
        WorldCoord3 next = wanted;
        if (d < 40.0) { // further away only after a respawn or at the start
            const double step = std::min(d, static_cast<double>((mode_.speed() + 2.5f) * dt)) / d;
            next = WorldCoord3(at.x + (wanted.x - at.x) * step, at.y, at.z + (wanted.z - at.z) * step);
        }
        place(companion_, local(mode_.walk(at, next)), direction(yaw_towards(at, wanted), 0.0f));
    }

    void show_enemy(size_t index) {
        const Enemy& e = mode_.enemies()[index];
        const Character& c = enemies_[index];
        const stratum::Vec3 feet = local(e.pos);
        const float half_height = e.captain ? 1.15f : 0.95f;
        BladePose blade{};
        float lean = 0.0f;
        float glow = c.glow;
        switch (e.state) {
            case EnemyState::Chase:
            case EnemyState::Return: lean = 0.12f; break;
            case EnemyState::Windup: // raised, and glowing brighter until the strike
                blade = BladePose{-0.3f, 1.5f, 0.0f, 2.1f};
                lean = -0.2f;
                glow += 2.0f + 3.0f * progress(1.0f - e.timer, 0.5f, 1.0f);
                break;
            case EnemyState::Recover:
                blade = BladePose{-0.2f, 0.9f, 0.0f, -0.35f};
                lean = 0.3f;
                break;
            case EnemyState::Stagger:
                blade = BladePose{-0.6f, 0.7f, -1.2f, -0.6f};
                lean = -0.35f;
                break;
            case EnemyState::Idle: break;
            case EnemyState::Dead: // lies on the ground
                place(c.body, feet + stratum::Vec3(0.0f, 0.4f, 0.0f), direction(e.yaw, 1.5f));
                place_blade(c.blade, feet, e.yaw, BladePose{-0.8f, 0.08f, 0.7f, 0.0f});
                set_glow(c.body, 0.0f);
                return;
        }
        place(c.body, feet + stratum::Vec3(0.0f, half_height, 0.0f), direction(e.yaw, -lean));
        place_blade(c.blade, feet, e.yaw, blade);
        set_glow(c.body, glow);
    }

    void set_glow(stratum::ecs::Entity e, float emissive) {
        if (auto* m = rt_.world().get<stratum::ecs::MaterialComponent>(e)) m->emissive = emissive;
    }

    // The effect file repeats all its stages every second. In the player's hands each one needs a reason.
    static void only_on_events(stratum::particles::VfxGraphInstance& graph) {
        stratum::particles::VfxAsset calm = graph.asset();
        calm.looping = false;
        for (stratum::particles::VfxEmitterStage& s : calm.stages) {
            s.bursts.clear();
            if (s.name != "curl_embers") s.spawn_rate = 0.0f;
        }
        (void)graph.reload_asset(std::move(calm));
    }

    void show_effects() {
        place(effects_, blade_tip_, stratum::Quat::identity()); // the ribbon follows the blade
        auto* graph = rt_.particles().find_vfx_graph(effects_);
        if (graph == nullptr) return;
        const auto burst = [&](const char* stage, uint32_t count, const stratum::Vec3& at) {
            (void)graph->trigger_burst(stage, count, at);
        };
        if (graph->asset().looping) only_on_events(*graph);
        // The trail and the embers belong to an attack.
        const bool swinging = mode_.action() == Action::Light || mode_.action() == Action::Heavy;
        for (const char* stage : {"blade_ribbon", "curl_embers"}) {
            (void)graph->set_stage_override(stage, {.spawn_rate_scale = swinging ? 1.0f : 0.0f, .curl_strength = {},
                                                    .soft_fade_dist = {}, .sub_emitters_enabled = {}});
        }
        const stratum::Vec3 body = local(mode_.position()) + stratum::Vec3(0.0f, 1.1f, 0.0f);
        for (const PlayerEvent e : mode_.events()) {
            switch (e) {
                case PlayerEvent::LightHit: burst("impact_sparks", 10u, blade_tip_); break;
                case PlayerEvent::HeavyHit:
                case PlayerEvent::GateStruck: burst("impact_sparks", 20u, blade_tip_); break;
                case PlayerEvent::Parried:
                case PlayerEvent::Riposte: burst("impact_sparks", 28u, blade_tip_); break;
                case PlayerEvent::HitTaken: burst("impact_sparks", 12u, body); break;
                case PlayerEvent::EnemyDefeated:
                case PlayerEvent::CaptainDefeated: burst("curl_embers", 24u, blade_tip_); break;
                case PlayerEvent::ShrineActivated:
                    burst("curl_embers", 32u, local(mode_.objective_position()) + stratum::Vec3(0.0f, 1.5f, 0.0f));
                    burst("aether_shards", 24u, local(mode_.objective_position()) + stratum::Vec3(0.0f, 1.8f, 0.0f));
                    break;
                default: break;
            }
        }
    }

    void show_camera() {
        const auto towards = [](const WorldCoord3& a, const WorldCoord3& b, double part) {
            return WorldCoord3(a.x + (b.x - a.x) * part, a.y + (b.y - a.y) * part, a.z + (b.z - a.z) * part);
        };
        const auto reach = [&](const WorldCoord3& a, const WorldCoord3& b) {
            return config_.camera_reach ? config_.camera_reach(a, b) : 1.0;
        };
        // Beside a wall the camera moves from the shoulder to the head, in front of one it moves closer.
        const WorldCoord3 head = mode_.camera_head();
        const WorldCoord3 shoulder = mode_.camera_target();
        const WorldCoord3 target = towards(head, shoulder, reach(head, shoulder));
        WorldCoord3 eye = mode_.camera_eye();
        eye.x += target.x - shoulder.x;
        eye.z += target.z - shoulder.z;
        eye = towards(target, eye, std::max(0.12, reach(target, eye)));
        const stratum::Vec3 from = local(eye);
        const stratum::Vec3 ahead = (local(target) - from).normalized();
        // A camera looks along its -Z side.
        place(camera_, from,
              stratum::Quat::from_axis_angle(stratum::Vec3(0.0f, 1.0f, 0.0f), std::atan2(-ahead.x, -ahead.z)) *
                  stratum::Quat::from_axis_angle(stratum::Vec3(1.0f, 0.0f, 0.0f),
                                                 std::asin(std::clamp(ahead.y, -0.999f, 0.999f))));
    }

    void play_with_bot(stratum::platform::InputSystem& in) {
        if (config_.test_menu && mode_.gate_open() && menu_step_ < kMenuTestDone) {
            PlayerControls::operate(in, PlayerInput{});
            test_menu(in);
            return;
        }
        // Decide once per tick and hold the keys during frames that do not simulate.
        PlayerInput next = bot_input_;
        next.turn = next.tilt = 0.0f;
        if (const uint64_t tick = rt_.clock().fixed_tick(); tick != bot_tick_) {
            bot_tick_ = tick;
            next = bot_input_ = bot_.next(mode_);
        }
        PlayerControls::operate(in, next);
    }

    // Presses the keys that a person would: Escape, down to Save, Enter, down to Load, Enter.
    void test_menu(stratum::platform::InputSystem& in) {
        using namespace stratum::platform;
        constexpr std::array<int, 5> kKeys{scancode::kEscape, scancode::kDown, scancode::kReturn, scancode::kDown,
                                           scancode::kReturn};
        const size_t key = menu_step_ / 2u;
        const bool press = menu_step_ % 2u == 0u;
        in.inject_key(kKeys[key], press);
        if (menu_step_ == 0u) {
            menu_tick_ = rt_.clock().fixed_tick();
            menu_hash_ = mode_.state_hash();
        } else if (press && !rt_.clock().is_paused()) {
            error_ = "The pause menu did not stop the game";
        }
        ++menu_step_;
        if (menu_step_ < kKeys.size() * 2u) return;
        // Loading ended the pause, at the tick and in the state that had been saved.
        if (rt_.clock().is_paused() || rt_.clock().fixed_tick() != menu_tick_ || mode_.state_hash() != menu_hash_ ||
            loads_ != 1u) {
            error_ = "Saving and loading through the pause menu did not restore the game";
        }
        menu_step_ = kMenuTestDone;
    }

    static constexpr float kBladeLength = 1.1f;
    static constexpr uint32_t kMenuTestDone = 100u;

    stratum::runtime::EngineRuntime& rt_;
    PlayerMode mode_;
    Config config_;
    PlayerControls controls_;
    PlayerHud hud_;
    Request request_ = Request::None;
    std::string error_;
    uint32_t loads_ = 0u;

    Character hero_{};
    std::vector<Character> enemies_;
    stratum::ecs::Entity companion_ = stratum::ecs::Entity::null();
    stratum::ecs::Entity camera_ = stratum::ecs::Entity::null();
    stratum::ecs::Entity effects_ = stratum::ecs::Entity::null();
    stratum::Vec3 blade_tip_{};

    Bot bot_{};
    PlayerInput bot_input_{};
    uint64_t bot_tick_ = UINT64_MAX;
    uint32_t menu_step_ = 0u;
    uint64_t menu_tick_ = 0u;
    uint64_t menu_hash_ = 0u;
};

} // namespace frontiers
