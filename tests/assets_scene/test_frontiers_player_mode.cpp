// Plays the player-controlled mode of Aether Frontiers through its input, without a window.

#include "../../samples/aether_frontiers/src/obstacle_map.hpp"
#include "../../samples/aether_frontiers/src/player_bot.hpp"
#include "../../samples/aether_frontiers/src/player_controls.hpp"
#include "../../samples/aether_frontiers/src/player_hud.hpp"
#include "../../samples/aether_frontiers/src/player_mode.hpp"
#include "../../samples/aether_frontiers/src/player_session.hpp"

#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

using namespace frontiers;
using stratum::WorldCoord3;

namespace {

constexpr float kDt = 1.0f / 60.0f;
constexpr float kPi = std::numbers::pi_v<float>;

double hills(double x, double z) { return 20.0 + 3.0 * std::sin(x * 0.02) + 2.0 * std::cos(z * 0.03); }

PlayerWorld make_world() {
    PlayerWorld w{};
    w.ground_y = hills;
    w.river = WorldCoord3(0.0, 0.0, 120.0);
    w.gate = WorldCoord3(20.0, 0.0, 240.0);
    w.shrine = WorldCoord3(44.0, 0.0, 256.0);
    return w;
}

// A view yaw of 0 looks along +Z, towards the river.
PlayerMode make_game(PlayerWorld w = make_world()) {
    return PlayerMode(std::move(w), WorldCoord3(0.0, 0.0, 0.0), 0.0f);
}

void run(PlayerMode& g, const PlayerInput& in, float seconds) {
    const int ticks = static_cast<int>(std::lround(seconds / kDt));
    for (int i = 0; i < ticks; ++i) g.tick(in, kDt);
}

PlayerInput press(bool PlayerInput::* key) {
    PlayerInput in{};
    in.*key = true;
    return in;
}

// Ticks without input until the event happens. Returns false after ten seconds.
bool wait_for(PlayerMode& g, PlayerEvent e) {
    for (int i = 0; i < 600; ++i) {
        g.tick(PlayerInput{}, kDt);
        if (g.had(e)) return true;
    }
    return false;
}

void add_outpost(PlayerMode& g) {
    g.add_enemy(WorldCoord3(30.0, 0.0, 250.0), true);
    g.add_enemy(WorldCoord3(24.0, 0.0, 250.0), false);
    g.add_enemy(WorldCoord3(34.0, 0.0, 246.0), false);
    g.add_enemy(WorldCoord3(38.0, 0.0, 258.0), false);
}

} // namespace

STRATUM_TEST(nothing_happens_without_input) {
    PlayerMode g = make_game();
    add_outpost(g);
    run(g, PlayerInput{}, 120.0f);
    STRATUM_EXPECT_EQ(g.position().x, 0.0);
    STRATUM_EXPECT_EQ(g.position().z, 0.0);
    STRATUM_EXPECT_TRUE(g.objective() == Objective::CrossRiver);
    STRATUM_EXPECT_FALSE(g.victory());
}

STRATUM_TEST(movement_follows_the_camera) {
    PlayerInput ahead{};
    ahead.forward = 1.0f;
    PlayerMode g = make_game();
    run(g, ahead, 2.0f);
    STRATUM_EXPECT_TRUE(g.position().z > 9.0 && std::abs(g.position().x) < 0.01);

    // Seen from behind, with +Z ahead and Y up, the right-hand side is -X.
    PlayerInput right{};
    right.right = 1.0f;
    PlayerMode r = make_game();
    run(r, right, 2.0f);
    STRATUM_EXPECT_TRUE(r.position().x < -9.0 && std::abs(r.position().z) < 0.01);

    // Looking to the right first makes "forward" go where "right" went before.
    PlayerInput look{};
    look.turn = kPi * 0.5f;
    PlayerMode t = make_game();
    t.tick(look, kDt);
    run(t, ahead, 2.0f);
    STRATUM_EXPECT_TRUE(t.position().x < -9.0 && std::abs(t.position().z) < 0.01);

    // Diagonal input is not faster.
    PlayerInput both{};
    both.forward = both.right = 1.0f;
    PlayerMode b = make_game();
    run(b, both, 2.0f);
    STRATUM_EXPECT_NEAR(b.speed(), rules::kWalkSpeed, 0.01f);
}

STRATUM_TEST(sprint_jump_and_ground_contact) {
    PlayerInput in{};
    in.forward = 1.0f;
    in.sprint = true;
    PlayerMode g = make_game();
    run(g, in, 2.0f);
    STRATUM_EXPECT_NEAR(g.speed(), rules::kSprintSpeed, 0.01f);
    STRATUM_EXPECT_NEAR(static_cast<float>(g.position().y), static_cast<float>(hills(g.position().x, g.position().z)), 1e-4f);

    PlayerMode j = make_game();
    const double floor = j.position().y;
    j.tick(press(&PlayerInput::jump), kDt);
    STRATUM_EXPECT_FALSE(j.grounded());
    double top = 0.0;
    for (int i = 0; i < 120 && !j.grounded(); ++i) {
        j.tick(press(&PlayerInput::jump), kDt); // pressing again in the air does nothing
        top = std::max(top, j.position().y - floor);
    }
    STRATUM_EXPECT_TRUE(j.grounded());
    STRATUM_EXPECT_TRUE(top > 1.0 && top < 1.5);
}

STRATUM_TEST(obstacles_stop_the_hero) {
    PlayerWorld w = make_world();
    w.slide = [](const WorldCoord3&, const WorldCoord3& to) { return WorldCoord3(to.x, to.y, std::min(to.z, 5.0)); };
    PlayerMode g = make_game(std::move(w));
    PlayerInput in{};
    in.forward = 1.0f;
    run(g, in, 4.0f);
    STRATUM_EXPECT_EQ(g.position().z, 5.0);
}

STRATUM_TEST(obstacle_shapes_push_bodies_out) {
    ObstacleMap m;
    (void)m.add_cylinder(0.0, 0.0, 1.0, 5.0);
    const size_t wall = m.add_box(40.0, 0.0, 6.0, 0.5, 0.0, 4.0);
    constexpr double kBody = 0.5;
    // A cylinder is left along its radius.
    WorldCoord3 p = m.slide(WorldCoord3(-3.0, 0.0, 0.0), WorldCoord3(-1.2, 0.0, 0.0), kBody);
    STRATUM_EXPECT_NEAR(p.x, -1.5, 1e-9);
    STRATUM_EXPECT_NEAR(p.z, 0.0, 1e-9);
    // Walking into a wall at an angle slides along it.
    p = m.slide(WorldCoord3(40.0, 0.0, -1.1), WorldCoord3(40.1, 0.0, -0.9), kBody);
    STRATUM_EXPECT_NEAR(p.x, 40.1, 1e-9);
    STRATUM_EXPECT_NEAR(p.z, -1.0, 1e-9);
    // Someone inside is moved to the closest side.
    p = m.slide(WorldCoord3(41.0, 0.0, 0.2), WorldCoord3(41.0, 0.0, 0.2), kBody);
    STRATUM_EXPECT_NEAR(p.z, 1.0, 1e-9);
    // Free places stay as they are, and so does everything once the wall is gone.
    p = m.slide(WorldCoord3(40.0, 0.0, 2.0), WorldCoord3(40.0, 0.0, 1.5), kBody);
    STRATUM_EXPECT_EQ(p.z, 1.5);
    m.set_solid(wall, false);
    p = m.slide(WorldCoord3(40.0, 0.0, 0.1), WorldCoord3(40.0, 0.0, 0.0), kBody);
    STRATUM_EXPECT_EQ(p.z, 0.0);

    // A turned box lies where the entity with the same rotation is drawn.
    for (const double yaw : {0.3, 1.2, 2.5, -0.8}) {
        ObstacleMap turned;
        (void)turned.add_box(-200.0, 300.0, 1.0, 8.0, yaw, 4.0);
        const stratum::Quat q =
            stratum::Quat::from_axis_angle(stratum::Vec3(0.0f, 1.0f, 0.0f), static_cast<float>(yaw));
        const auto at = [&](float lx, float lz) {
            const stratum::Vec3 v = q.rotate(stratum::Vec3(lx, 0.0f, lz));
            return WorldCoord3(-200.0 + static_cast<double>(v.x), 0.0, 300.0 + static_cast<double>(v.z));
        };
        const auto moved = [&](const WorldCoord3& w) { return distance_xz(turned.slide(w, w, 0.25), w); };
        STRATUM_EXPECT_EQ(moved(at(0.0f, 8.5f)), 0.0);
        STRATUM_EXPECT_EQ(moved(at(1.5f, 7.0f)), 0.0);
        STRATUM_EXPECT_NEAR(moved(at(0.9f, 7.0f)), 0.35, 1e-4);
        STRATUM_EXPECT_NEAR(moved(at(0.0f, 7.9f)), 0.35, 1e-4);
    }
}

STRATUM_TEST(the_camera_is_blocked_only_by_things_that_are_high_enough) {
    ObstacleMap m;
    (void)m.add_box(0.0, 0.0, 5.0, 0.5, 0.0, 4.0);
    const WorldCoord3 hero(0.0, 1.7, 3.0);
    STRATUM_EXPECT_EQ(m.free_fraction(hero, WorldCoord3(0.0, 1.7, 9.0), 0.25), 1.0);
    STRATUM_EXPECT_NEAR(m.free_fraction(hero, WorldCoord3(0.0, 1.7, -3.0), 0.25), 0.35, 0.05);
    STRATUM_EXPECT_EQ(m.free_fraction(WorldCoord3(0.0, 6.0, 3.0), WorldCoord3(0.0, 6.0, -3.0), 0.25), 1.0);
}

STRATUM_TEST(raiders_do_not_walk_through_walls) {
    ObstacleMap m;
    (void)m.add_box(0.0, 8.0, 40.0, 0.5, 0.0, 4.0);
    PlayerWorld w = make_world();
    w.slide = [&m](const WorldCoord3& a, const WorldCoord3& b) { return m.slide(a, b, 0.4); };
    PlayerMode g = make_game(std::move(w));
    g.add_enemy(WorldCoord3(0.0, 0.0, 12.0), false);
    g.add_enemy(WorldCoord3(10.0, 0.0, 8.2), false); // would start inside the wall
    STRATUM_EXPECT_NEAR(g.enemies()[1].home.z, 8.9, 1e-9);
    run(g, PlayerInput{}, 20.0f);
    STRATUM_EXPECT_TRUE(g.enemies()[0].state == EnemyState::Chase);
    STRATUM_EXPECT_NEAR(g.enemies()[0].pos.z, 8.9, 1e-6);
    STRATUM_EXPECT_EQ(g.hp(), rules::kMaxHp);
}

STRATUM_TEST(nobody_strikes_through_a_wall) {
    ObstacleMap m;
    const size_t wall = m.add_box(0.0, 8.0, 40.0, 0.5, 0.0, hills(0.0, 8.0) + 4.0);
    PlayerWorld w = make_world();
    w.slide = [&m](const WorldCoord3& a, const WorldCoord3& b) { return m.slide(a, b, 0.4); };
    w.clear = [&m](const WorldCoord3& a, const WorldCoord3& b) { return m.free_fraction(a, b, 0.0) >= 1.0; };
    PlayerMode g = make_game(std::move(w));
    g.add_enemy(WorldCoord3(0.0, 0.0, 12.0), false);
    PlayerInput walk{};
    walk.forward = 1.0f;
    run(g, walk, 4.0f);
    STRATUM_EXPECT_NEAR(distance_xz(g.position(), g.enemies()[0].pos), 1.8, 1e-3); // within reach, but for the wall
    for (int i = 0; i < 600; ++i) {
        PlayerInput in{};
        in.light = i % 60 == 0;
        in.heavy = i % 60 == 30;
        g.tick(in, kDt);
    }
    STRATUM_EXPECT_EQ(g.hp(), rules::kMaxHp);
    STRATUM_EXPECT_EQ(g.enemies()[0].hp, g.enemies()[0].max_hp);

    run(g, PlayerInput{}, 1.5f); // until the last swing is over
    m.set_solid(wall, false);
    PlayerMode struck = g;
    STRATUM_EXPECT_TRUE(wait_for(struck, PlayerEvent::HitTaken));
    g.tick(press(&PlayerInput::light), kDt);
    STRATUM_EXPECT_TRUE(wait_for(g, PlayerEvent::LightHit));
}

STRATUM_TEST(an_attack_hits_unless_it_is_dodged_or_parried) {
    const auto fight = [](const PlayerInput& answer, float before_hit) {
        PlayerMode g = make_game();
        g.add_enemy(WorldCoord3(0.0, 0.0, 1.5), false);
        STRATUM_EXPECT_TRUE(wait_for(g, PlayerEvent::EnemyWindup));
        while (g.enemies()[0].timer > before_hit) g.tick(PlayerInput{}, kDt);
        g.tick(answer, kDt);
        for (int i = 0; i < 60; ++i) {
            if (g.had(PlayerEvent::Parried) || g.had(PlayerEvent::AttackEvaded) || g.had(PlayerEvent::HitTaken)) break;
            g.tick(PlayerInput{}, kDt);
        }
        return g;
    };
    const PlayerMode idle = fight(PlayerInput{}, 0.15f);
    STRATUM_EXPECT_TRUE(idle.had(PlayerEvent::HitTaken));
    STRATUM_EXPECT_NEAR(idle.hp(), rules::kMaxHp - 10.0f, 1e-3f);

    PlayerInput through = press(&PlayerInput::dodge); // forwards, past the enemy
    through.forward = 1.0f;
    const PlayerMode dodged = fight(through, 0.05f);
    STRATUM_EXPECT_EQ(dodged.hp(), rules::kMaxHp);
    STRATUM_EXPECT_TRUE(dodged.stamina() < rules::kMaxStamina);

    const PlayerMode parried = fight(press(&PlayerInput::parry), 0.15f);
    STRATUM_EXPECT_TRUE(parried.had(PlayerEvent::Parried));
    STRATUM_EXPECT_EQ(parried.hp(), rules::kMaxHp);
    STRATUM_EXPECT_TRUE(parried.enemies()[0].state == EnemyState::Stagger);

    // Too early, the window has closed when the hit lands.
    const PlayerMode early = fight(press(&PlayerInput::parry), 0.40f);
    STRATUM_EXPECT_TRUE(early.had(PlayerEvent::HitTaken));

    // The strike after a parry does more damage.
    PlayerMode strike = parried;
    strike.tick(press(&PlayerInput::light), kDt);
    STRATUM_EXPECT_TRUE(wait_for(strike, PlayerEvent::Riposte));
    STRATUM_EXPECT_NEAR(strike.enemies()[0].hp, 60.0f - 18.0f * rules::kRiposteFactor, 1e-3f);
}

STRATUM_TEST(heavy_attacks_and_dodges_need_stamina) {
    PlayerMode g = make_game();
    int dodges = 0;
    for (int i = 0; i < 180; ++i) {
        g.tick(press(&PlayerInput::dodge), kDt);
        if (g.had(PlayerEvent::Dodged)) ++dodges;
        STRATUM_EXPECT_TRUE(g.stamina() >= 0.0f);
    }
    STRATUM_EXPECT_TRUE(dodges >= 4 && dodges <= 6);
}

STRATUM_TEST(only_a_heavy_attack_opens_the_gate) {
    int strikes = 0;
    PlayerWorld w = make_world();
    w.gate = WorldCoord3(0.0, 0.0, 3.0);
    w.strike_gate = [&strikes] { return ++strikes >= 2; };
    PlayerMode g = make_game(std::move(w));
    g.tick(press(&PlayerInput::light), kDt);
    run(g, PlayerInput{}, 1.0f);
    STRATUM_EXPECT_EQ(strikes, 0);
    g.tick(press(&PlayerInput::heavy), kDt);
    run(g, PlayerInput{}, 1.0f);
    STRATUM_EXPECT_EQ(strikes, 1);
    STRATUM_EXPECT_FALSE(g.gate_open());
    g.tick(press(&PlayerInput::heavy), kDt);
    run(g, PlayerInput{}, 1.0f);
    STRATUM_EXPECT_TRUE(g.gate_open());
}

STRATUM_TEST(the_shrine_stays_sealed_until_the_captain_is_defeated) {
    PlayerWorld w = make_world();
    w.gate = WorldCoord3(0.0, 0.0, 3.0);
    w.shrine = WorldCoord3(0.0, 0.0, 2.0);
    PlayerMode g = make_game(w);
    g.add_enemy(WorldCoord3(0.0, 0.0, 200.0), true);
    g.tick(press(&PlayerInput::interact), kDt);
    STRATUM_EXPECT_TRUE(g.had(PlayerEvent::ShrineSealed));
    g.tick(press(&PlayerInput::heavy), kDt);
    STRATUM_EXPECT_TRUE(wait_for(g, PlayerEvent::GateBreached));
    g.tick(press(&PlayerInput::interact), kDt);
    STRATUM_EXPECT_TRUE(g.had(PlayerEvent::ShrineSealed)); // open gate, but the captain lives
    STRATUM_EXPECT_FALSE(g.victory());

    PlayerMode free = make_game(w); // nobody guards this one
    free.tick(press(&PlayerInput::heavy), kDt);
    STRATUM_EXPECT_TRUE(wait_for(free, PlayerEvent::GateBreached));
    free.tick(press(&PlayerInput::interact), kDt);
    STRATUM_EXPECT_TRUE(free.victory());
}

STRATUM_TEST(death_returns_the_hero_to_the_checkpoint) {
    PlayerMode g = make_game();
    g.add_enemy(WorldCoord3(0.0, 0.0, 118.0), true);
    PlayerInput in{};
    in.forward = 1.0f;
    for (int i = 0; i < 3600 && !g.river_crossed(); ++i) g.tick(in, kDt);
    STRATUM_EXPECT_TRUE(g.river_crossed());
    const WorldCoord3 checkpoint = g.checkpoint();
    for (int i = 0; i < 3600 && g.deaths() == 0u; ++i) {
        in.forward = distance_xz(g.position(), g.enemies()[0].pos) > 1.5 ? 1.0f : 0.0f;
        g.tick(in, kDt);
    }
    STRATUM_EXPECT_EQ(g.deaths(), 1u);
    STRATUM_EXPECT_EQ(g.hp(), 0.0f);
    STRATUM_EXPECT_TRUE(wait_for(g, PlayerEvent::Respawned));
    STRATUM_EXPECT_EQ(g.hp(), rules::kMaxHp);
    STRATUM_EXPECT_TRUE(distance_xz(g.position(), checkpoint) < 0.01);
    STRATUM_EXPECT_EQ(g.enemies()[0].hp, g.enemies()[0].max_hp);
}

STRATUM_TEST(the_whole_game_can_be_won_and_lost_through_input) {
    const auto play = [](bool defends, std::vector<PlayerInput>* record) {
        PlayerMode g = make_game();
        add_outpost(g);
        Bot bot{.defends = defends};
        for (int i = 0; i < 60 * 180 && !g.victory(); ++i) {
            const PlayerInput in = bot.next(g);
            if (record != nullptr) record->push_back(in);
            g.tick(in, kDt);
        }
        std::printf("  defends=%d victory=%d time=%.1fs deaths=%u hp=%.0f\n", defends ? 1 : 0, g.victory() ? 1 : 0,
                    static_cast<double>(g.play_time()), g.deaths(), static_cast<double>(g.hp()));
        return g;
    };
    std::vector<PlayerInput> inputs;
    const PlayerMode won = play(true, &inputs);
    STRATUM_EXPECT_TRUE(won.victory());
    STRATUM_EXPECT_EQ(won.deaths(), 0u);

    // The same input gives the same game, and leaving out the parries gives another one.
    PlayerMode again = make_game();
    add_outpost(again);
    for (const PlayerInput& in : inputs) again.tick(in, kDt);
    STRATUM_EXPECT_EQ(again.state_hash(), won.state_hash());

    const PlayerMode careless = play(false, nullptr);
    STRATUM_EXPECT_TRUE(careless.deaths() > 0u);
    STRATUM_EXPECT_NE(careless.state_hash(), won.state_hash());
}

STRATUM_TEST(a_loaded_game_continues_exactly) {
    // Saves at many moments of a careless game, which includes combos, hits, a death and the time before the respawn.
    PlayerMode g = make_game();
    add_outpost(g);
    Bot bot{.defends = false};
    stratum::scene::SaveCustomBag bag;
    int saves = 0;
    int differences = 0;
    for (int i = 0; i < 60 * 180 && !g.victory(); ++i) {
        g.tick(bot.next(g), kDt);
        if (i % 13 != 0) continue;
        ++saves;
        bag.clear();
        g.save(bag);
        PlayerMode loaded = make_game();
        add_outpost(loaded);
        STRATUM_EXPECT_TRUE(loaded.load(bag));
        PlayerMode original = g;
        Bot bot_a = bot;
        Bot bot_b = bot;
        for (int k = 0; k < 240; ++k) {
            original.tick(bot_a.next(original), kDt);
            loaded.tick(bot_b.next(loaded), kDt);
            if (loaded.state_hash() != original.state_hash()) ++differences;
        }
    }
    STRATUM_EXPECT_TRUE(saves > 100);
    STRATUM_EXPECT_EQ(differences, 0);

    // A save of another game, or an incomplete one, is refused and changes nothing.
    PlayerMode other = make_game();
    STRATUM_EXPECT_FALSE(other.load(bag));
    add_outpost(other);
    const uint64_t before = other.state_hash();
    STRATUM_EXPECT_TRUE(bag.erase("player.hp"));
    STRATUM_EXPECT_FALSE(other.load(bag));
    STRATUM_EXPECT_EQ(other.state_hash(), before);
}

STRATUM_TEST(controls_reach_the_rules) {
    using namespace stratum::platform;
    InputSystem in;
    PlayerControls controls;
    PlayerControls::bind(in);
    stratum::runtime::FixedStepInputBuffer buffer;
    // One frame at 60 frames per second, which runs one simulation tick.
    const auto frame = [&](const std::function<void()>& events) {
        in.begin_frame();
        events();
        controls.add_gamepad(in, kDt);
        buffer.latch_frame(in, kDt);
        buffer.begin_fixed_step(kDt);
        const PlayerInput out = PlayerControls::read(buffer);
        buffer.end_fixed_step();
        return out;
    };
    constexpr int kKeyW = scancode::kW;
    PlayerInput p = frame([&] {
        in.on_sdl_key(kKeyW, true, false);
        in.on_sdl_key(scancode::kLShift, true, false);
        in.on_sdl_mouse_motion(100.0f, 40.0f);
        in.on_sdl_mouse_button(1u, true);
    });
    STRATUM_EXPECT_TRUE(p.forward == 1.0f && p.sprint && p.light && !p.heavy && !p.jump);
    STRATUM_EXPECT_NEAR(p.turn, 0.25f, 1e-5f);
    STRATUM_EXPECT_NEAR(p.tilt, -0.1f, 1e-5f);
    p = frame([] {});
    STRATUM_EXPECT_TRUE(p.forward == 1.0f && p.sprint && !p.light); // still held, but not pressed again
    STRATUM_EXPECT_EQ(p.turn, 0.0f);
    p = frame([&] {
        in.on_sdl_mouse_button(3u, true);
        in.on_sdl_key(PlayerControls::kKeyQ, true, false);
        in.on_sdl_key(PlayerControls::kKeyE, true, false);
        in.on_sdl_key(scancode::kLCtrl, true, false);
        in.on_sdl_key(scancode::kSpace, true, false);
    });
    STRATUM_EXPECT_TRUE(p.heavy && p.parry && p.interact && p.dodge && p.jump);
    p = frame([&] { in.on_sdl_key(scancode::kEscape, true, false); });
    STRATUM_EXPECT_FALSE(in.is_pressed(ActionId::Quit)); // opens the menu instead of closing the window

    // The gamepad works beside a held key and does not release it.
    p = frame([&] {
        in.inject_gamepad_connected(0u, 1u, true);
        in.inject_gamepad_button(0u, GamepadButton::West, true);
        in.inject_gamepad_button(0u, GamepadButton::East, true);
        in.on_sdl_mouse_button(1u, false);
        in.on_sdl_mouse_button(3u, false);
        in.on_sdl_key(scancode::kLCtrl, false, false);
    });
    p = frame([&] {
        in.inject_gamepad_button(0u, GamepadButton::West, false);
        in.inject_gamepad_axis(0u, GamepadAxis::RightX, 1.0f);
    });
    STRATUM_EXPECT_TRUE(p.sprint && p.forward == 1.0f);
    STRATUM_EXPECT_NEAR(p.turn, PlayerControls::kStickRadiansPerSecond * kDt, 1e-4f);
    p = frame([&] { in.inject_gamepad_button(0u, GamepadButton::West, true); });
    STRATUM_EXPECT_TRUE(p.light);

    // The engine gives B and the right shoulder a meaning of its own, which must not get through.
    p = frame([&] { in.inject_gamepad_button(0u, GamepadButton::East, false); });
    STRATUM_EXPECT_TRUE(p.sprint); // Shift is still held
    p = frame([&] { in.inject_gamepad_button(0u, GamepadButton::West, false); });
    p = frame([&] { in.inject_gamepad_button(0u, GamepadButton::RightShoulder, true); });
    STRATUM_EXPECT_TRUE(p.heavy && !p.light);
    p = frame([&] { in.on_sdl_key(scancode::kLShift, false, false); });
    STRATUM_EXPECT_FALSE(p.sprint);
    p = frame([&] { in.inject_gamepad_button(0u, GamepadButton::East, true); });
    STRATUM_EXPECT_TRUE(p.dodge && !p.sprint);
    p = frame([&] { in.inject_gamepad_button(0u, GamepadButton::LeftStick, true); });
    p = frame([&] { in.inject_gamepad_button(0u, GamepadButton::East, false); });
    STRATUM_EXPECT_TRUE(p.sprint); // the stick is still pressed

    // A key that the system does not know arrives as 0 and must not close the window.
    p = frame([&] { in.on_sdl_key(0, true, false); });
    STRATUM_EXPECT_FALSE(in.is_pressed(ActionId::Quit));
}

STRATUM_TEST(the_test_player_wins_through_the_real_controls) {
    stratum::platform::InputSystem in;
    PlayerControls::bind(in);
    stratum::runtime::FixedStepInputBuffer buffer;
    PlayerMode g = make_game();
    add_outpost(g);
    Bot bot{};
    for (int i = 0; i < 60 * 180 && !g.victory(); ++i) {
        in.begin_frame();
        PlayerControls::operate(in, bot.next(g));
        buffer.latch_frame(in, kDt);
        buffer.begin_fixed_step(kDt);
        g.tick(PlayerControls::read(buffer), kDt);
        buffer.end_fixed_step();
    }
    STRATUM_EXPECT_TRUE(g.victory());
}

STRATUM_TEST(the_test_player_walks_around_buildings) {
    ObstacleMap m;
    (void)m.add_box(0.0, 60.0, 6.0, 4.5, 0.0, 8.0);    // straight across the way to the river
    (void)m.add_box(10.0, 180.0, 12.0, 1.0, 0.1, 4.0); // and to the gate
    (void)m.add_cylinder(0.0, 30.0, 0.5, 8.0);
    PlayerWorld w = make_world();
    w.slide = [&m](const WorldCoord3& a, const WorldCoord3& b) { return m.slide(a, b, 0.4); };
    PlayerMode g = make_game(std::move(w));
    add_outpost(g);
    Bot bot{};
    for (int i = 0; i < 60 * 120 && !g.victory(); ++i) g.tick(bot.next(g), kDt);
    std::printf("  time=%.1fs\n", static_cast<double>(g.play_time()));
    STRATUM_EXPECT_TRUE(g.victory());
}

STRATUM_TEST(the_camera_stays_above_the_ground) {
    PlayerMode g = make_game();
    PlayerInput up{};
    up.tilt = 0.1f;
    run(g, up, 1.0f);
    const WorldCoord3 eye = g.camera_eye();
    STRATUM_EXPECT_TRUE(eye.y >= hills(eye.x, eye.z) + 0.39);
    STRATUM_EXPECT_TRUE(eye.z < g.position().z); // behind the hero
    STRATUM_EXPECT_TRUE(eye.x < g.position().x); // and over the right shoulder: +Z is ahead, so right is -X
    STRATUM_EXPECT_NEAR(g.camera_target().x - g.camera_head().x, eye.x - g.camera_head().x, 1e-9); // looking straight ahead
}

namespace {

// A running game without a window, whose keys the test presses.
struct Game {
    stratum::runtime::EngineRuntime rt;
    std::unique_ptr<PlayerSession> session;
    std::function<void(stratum::platform::InputSystem&)> keys;
    bool ready = false;

    Game(const std::filesystem::path& save, bool replay) {
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_audio = false;
        stratum::runtime::RuntimeHooks hooks{};
        hooks.on_frame_input = [this](stratum::runtime::EngineRuntime& r, float dt) {
            if (session == nullptr) return;
            if (keys) std::exchange(keys, nullptr)(r.input());
            session->on_frame_input(dt);
        };
        hooks.on_fixed_update = [this](stratum::runtime::EngineRuntime&, float dt) {
            if (session == nullptr) return;
            session->tick(dt);
            session->show(dt);
        };
        ready = rt.init(cfg, std::move(hooks)).has_value() && rt.ui_context() != nullptr;
        if (!ready) return;
        stratum::scene::SceneDocument scene{}; // saved games belong to a scene
        scene.name = "PlayerModeTest";
        ready = rt.load_scene_document(scene, {}).has_value();
        if (!ready) return;
        PlayerSession::Config c{};
        c.save_path = save;
        c.replay = replay;
        c.pack = [] { return stratum::scene::SaveCustomBag{}; };
        c.unpack = [](const stratum::scene::SaveCustomBag&) {};
        session = std::make_unique<PlayerSession>(rt, make_game(), std::move(c));
    }

    void frame(std::function<void(stratum::platform::InputSystem&)> k = {}) {
        keys = std::move(k);
        STRATUM_EXPECT_TRUE(rt.step_frame(kDt).has_value());
        session->after_frame();
        STRATUM_EXPECT_TRUE(session->error().empty());
    }
    void tap(int key) {
        frame([key](auto& in) { in.on_sdl_key(key, true, false); });
        frame([key](auto& in) { in.on_sdl_key(key, false, false); });
    }
};

} // namespace

// Loading brings back the saved game, but the keys are where the player's fingers are now.
STRATUM_TEST(loading_keeps_the_keys_as_they_are_held_now) {
    using namespace stratum::platform;
    const std::filesystem::path save = std::filesystem::temp_directory_path() / "frontiers_player_mode_keys.stsave";
    const auto remove_saves = [&] {
        std::error_code ec;
        std::filesystem::remove(save, ec);
        std::filesystem::remove(save.string() + ".bak", ec);
    };
    remove_saves();
    {
        Game g(save, false);
        STRATUM_EXPECT_TRUE(g.ready);
        if (!g.ready) return;
        const int walk = scancode::kW;
        g.frame([&](auto& in) { in.on_sdl_key(walk, true, false); });
        for (int i = 0; i < 30; ++i) g.frame();
        g.tap(scancode::kEscape);
        STRATUM_EXPECT_TRUE(g.rt.clock().is_paused());
        g.tap(scancode::kDown);
        const WorldCoord3 saved_at = g.session->mode().position();
        STRATUM_EXPECT_TRUE(saved_at.z > 1.0);
        g.tap(scancode::kReturn); // Save, while W is held
        STRATUM_EXPECT_TRUE(std::filesystem::exists(save));
        g.tap(scancode::kEscape);
        for (int i = 0; i < 60; ++i) g.frame();
        STRATUM_EXPECT_TRUE(g.session->mode().position().z > saved_at.z + 2.0);

        g.frame([&](auto& in) { in.on_sdl_key(walk, false, false); });
        g.tap(scancode::kEscape);
        g.tap(scancode::kDown);
        g.tap(scancode::kDown);
        g.tap(scancode::kReturn); // Load, now that W is released
        STRATUM_EXPECT_FALSE(g.rt.clock().is_paused());
        STRATUM_EXPECT_FALSE(g.rt.input().is_key_pressed(walk));
        for (int i = 0; i < 60; ++i) g.frame();
        STRATUM_EXPECT_NEAR(g.session->mode().position().z, saved_at.z, 1.0); // only slowed down from the saved speed
        // The first press of the key that chose Load works.
        g.frame([&](auto& in) { in.on_sdl_key(scancode::kSpace, true, false); });
        STRATUM_EXPECT_TRUE(g.session->mode().had(PlayerEvent::Jumped));
    }
    {
        // A replay is one unbroken game.
        Game g(save, true);
        STRATUM_EXPECT_TRUE(g.ready);
        if (!g.ready) return;
        for (int i = 0; i < 90; ++i) g.frame();
        const uint64_t tick = g.rt.clock().fixed_tick();
        for (const int key : {scancode::kEscape, scancode::kDown, scancode::kDown, scancode::kReturn}) g.tap(key);
        STRATUM_EXPECT_TRUE(g.rt.clock().is_paused());
        STRATUM_EXPECT_TRUE(g.rt.clock().fixed_tick() >= tick);
        STRATUM_EXPECT_NEAR(g.session->mode().position().z, 0.0, 1e-9);
    }
    remove_saves();
}

// Nothing on the screen may stick out of its panel, whatever happens in the game.
STRATUM_TEST(every_text_fits_its_panel) {
    namespace ui = stratum::ui;
    ui::UiContext ctx;
    STRATUM_EXPECT_TRUE(ctx.init().has_value());
    PlayerHud hud;
    hud.build(ctx, {});
    size_t texts = 0u;
    const std::function<void(ui::UiNodeId)> check = [&](ui::UiNodeId id) {
        const ui::UiNode* n = ctx.tree().get(id);
        if (n == nullptr || !n->visible) return;
        const ui::UiNode* parent = ctx.tree().get(n->parent);
        if (parent != nullptr && !parent->screen_rect.empty() &&
            (n->screen_rect.x < parent->screen_rect.x - 0.5f || n->screen_rect.y < parent->screen_rect.y - 0.5f ||
             n->screen_rect.right() > parent->screen_rect.right() + 0.5f ||
             n->screen_rect.bottom() > parent->screen_rect.bottom() + 0.5f)) {
            std::printf("  outside its panel: %s \"%s\"\n", n->name.c_str(), n->text.c_str());
            STRATUM_EXPECT_TRUE(false);
        }
        if (!n->text.empty()) {
            ++texts;
            const float width = ctx.font().measure_text(n->text, n->font_size).width * ctx.last_scale();
            if (width > n->screen_rect.w) {
                std::printf("  %.0f px too long: \"%s\"\n", static_cast<double>(width - n->screen_rect.w), n->text.c_str());
                STRATUM_EXPECT_TRUE(false);
            }
        }
        for (const ui::UiNodeId child : n->children) check(child);
    };
    const auto look = [&] {
        ctx.layout_and_build(1280u, 720u);
        check(ctx.tree().root());
    };

    PlayerMode g = make_game();
    add_outpost(g);
    Bot bot{};
    Objective shown = Objective::Done;
    for (int i = 0; i < 60 * 180 && !g.victory(); ++i) {
        g.tick(bot.next(g), kDt);
        hud.update(g, kDt);
        if (std::exchange(shown, g.objective()) != g.objective() || g.victory()) look();
    }
    STRATUM_EXPECT_TRUE(g.victory());
    for (uint8_t e = 0u; e <= static_cast<uint8_t>(PlayerEvent::Respawned); ++e) {
        if (const std::string_view m = PlayerHud::message_for(static_cast<PlayerEvent>(e)); !m.empty()) {
            hud.say(m);
            hud.update(g, 0.0f);
            hud.say(m); // the last event of the game may have replaced it
            look();
        }
    }
    hud.open_menu(true);
    for (const char* note : {"There is no saved game", "This saved game is from another version", "Saved",
                             "Saving failed. The log has the details", "Loading failed. The log has the details",
                             "A replay cannot load a saved game"}) {
        hud.menu_note(note);
        look();
    }
    std::printf("  %zu texts\n", texts);
    STRATUM_EXPECT_TRUE(texts >= 30u);
}

int main() {
    return stratum::test::run_all_tests();
}
