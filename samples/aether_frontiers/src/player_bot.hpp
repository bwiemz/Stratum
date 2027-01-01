#pragma once

// A simple test player for the player-controlled mode. It sees what a person would see on the screen and only ever
// produces input, so a game that it wins has gone through the same controls and rules as a game played by a person.

#include "player_mode.hpp"

#include <algorithm>
#include <cmath>

namespace frontiers {

// Looks at the objective, runs there, walks around what is in the way, and reacts to what the enemies do.
struct Bot {
    bool defends = true;
    int cooldown = 0;

    double last_distance = 0.0;
    int blocked = 0;       // ticks without getting closer
    int detour = 0;        // ticks left to walk sideways
    int detour_length = 45; // doubles, and changes sides, until the way is free
    float side = 1.0f;

    PlayerInput next(const PlayerMode& g) {
        PlayerInput in{};
        const Enemy* threat = nullptr;
        double nearest = 9.0;
        for (const Enemy& e : g.enemies()) {
            const double d = distance_xz(g.position(), e.pos);
            if (e.alive() && d < nearest && g.clear_between(g.position(), e.pos)) {
                threat = &e;
                nearest = d;
            }
        }
        const WorldCoord3 goal = threat != nullptr ? threat->pos : g.objective_position();
        const double d = distance_xz(g.position(), goal);
        const float off = wrap_angle(yaw_towards(g.position(), goal) - g.view_yaw());
        in.turn = -std::clamp(off, -0.15f, 0.15f);
        cooldown = std::max(0, cooldown - 1);

        if (defends) {
            for (const Enemy& e : g.enemies()) {
                if (e.state != EnemyState::Windup || distance_xz(g.position(), e.pos) > 3.2) continue;
                if (e.timer < 0.12f && cooldown == 0) {
                    in.parry = true;
                    cooldown = 12;
                    return in;
                }
                if (e.timer < 0.45f) return in; // wait for it
            }
        }
        const bool facing = std::abs(off) < 0.3f;
        if (threat != nullptr) {
            in.forward = d > 2.0 ? 1.0f : 0.0f;
            in.light = facing && d < 2.4 && cooldown == 0;
        } else if (g.objective() == Objective::BreachGate) {
            in.forward = d > 4.0 ? 1.0f : 0.0f;
            in.sprint = d > 12.0;
            in.heavy = facing && d <= 4.5 && g.action() == Action::None;
        } else {
            in.forward = d > 2.0 ? 1.0f : 0.0f;
            in.sprint = d > 12.0;
            in.interact = g.objective() == Objective::ActivateShrine && d < 3.0;
        }
        if (in.light) cooldown = 20;
        walk_around(in, d);
        return in;
    }

private:
    void walk_around(PlayerInput& in, double distance) {
        if (detour > 0) {
            --detour;
            in.right = side;
            in.forward = 0.0f;
        } else if (in.forward > 0.0f) {
            blocked = last_distance - distance < 0.02 ? blocked + 1 : std::max(0, blocked - 2);
            if (blocked == 0) detour_length = 45;
            if (blocked > 30) {
                detour = detour_length;
                detour_length = std::min(detour_length * 2, 360);
                side = -side;
                blocked = 10;
            }
        }
        last_distance = distance;
    }
};

} // namespace frontiers
