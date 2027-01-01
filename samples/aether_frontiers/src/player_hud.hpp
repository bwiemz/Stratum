#pragma once

// On-screen display and pause menu of the player-controlled mode.

#include "player_mode.hpp"

#include "stratum/ui/ui_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numbers>
#include <string>
#include <string_view>
#include <utility>

namespace frontiers {

class PlayerHud {
public:
    struct MenuActions {
        std::function<void()> resume;
        std::function<void()> save;
        std::function<void()> load;
        std::function<void()> quit;
    };

    void build(stratum::ui::UiContext& ui, MenuActions actions) {
        using namespace stratum::ui;
        ui_ = &ui;
        ui.clear_widgets();

        const UiNodeId status = panel("PlayerStatus", {0.0f, 1.0f}, {18.0f, -18.0f}, {300.0f, 62.0f});
        hp_bar_ = bar("PlayerHp", status, 276.0f, 14.0f, UiColor::from_rgba8(214, 64, 62, 255));
        stamina_bar_ = bar("PlayerStamina", status, 276.0f, 9.0f, UiColor::from_rgba8(112, 200, 92, 255));

        const UiNodeId quest = panel("PlayerObjective", {0.5f, 0.0f}, {0.0f, 14.0f}, {520.0f, 78.0f});
        objective_ = label("ObjectiveText", quest, 13.0f, 496.0f);
        // The marker moves along this strip towards the side on which the objective is.
        compass_ = ui.tree().create_panel("Compass", quest);
        if (UiNode* n = ui.tree().get(compass_)) {
            n->layout.size = {kCompassWidth, 10.0f};
            n->style.bg_color = UiColor::from_rgba8(40, 48, 62, 220);
            n->style.border_width = 0.0f;
        }
        marker_ = ui.tree().create_panel("CompassMarker", compass_);
        if (UiNode* n = ui.tree().get(marker_)) {
            n->layout.size = {kMarkerWidth, 10.0f};
            n->style.bg_color = UiColor::from_rgba8(255, 214, 110, 255);
            n->style.border_width = 0.0f;
        }

        distance_ = label("ObjectiveDistance", quest, 13.0f, 496.0f);

        captain_panel_ = panel("CaptainStatus", {0.5f, 0.0f}, {0.0f, 100.0f}, {360.0f, 48.0f});
        set_text(label("CaptainName", captain_panel_, 13.0f, 336.0f), "Raider captain");
        captain_bar_ = bar("CaptainHp", captain_panel_, 336.0f, 10.0f, UiColor::from_rgba8(226, 120, 48, 255));
        show(captain_panel_, false);

        message_panel_ = panel("PlayerMessage", {0.5f, 1.0f}, {0.0f, -96.0f}, {520.0f, 38.0f});
        message_ = label("MessageText", message_panel_, 15.0f, 496.0f);
        show(message_panel_, false);

        build_menu(std::move(actions));
    }

    // Shows what the player needs to know right now. Called once per simulation tick.
    void update(const PlayerMode& g, float dt) {
        if (ui_ == nullptr) return;
        set_value(hp_bar_, g.hp() / rules::kMaxHp);
        set_value(stamina_bar_, g.stamina() / rules::kMaxStamina);

        const WorldCoord3 goal = g.objective_position();
        const double distance = distance_xz(g.position(), goal);
        set_text(objective_, std::string(PlayerMode::text_for(g.objective())));
        const bool at_shrine = g.objective() == Objective::ActivateShrine && distance <= rules::kShrineRadius;
        set_text(distance_, g.objective() == Objective::Done ? "Esc  menu"
                            : at_shrine                     ? "Press E"
                                                            : std::to_string(std::lround(distance)) + " m");
        show(compass_, g.objective() != Objective::Done);
        if (stratum::ui::UiNode* n = ui_->tree().get(marker_)) {
            // A smaller yaw is further to the right.
            const float right = wrap_angle(g.view_yaw() - yaw_towards(g.position(), goal));
            const float at = std::clamp(right / (std::numbers::pi_v<float> * 0.5f), -1.0f, 1.0f);
            n->layout.offset_min.x = (at + 1.0f) * 0.5f * (kCompassWidth - kMarkerWidth);
        }

        const Enemy* captain = nullptr;
        for (const Enemy& e : g.enemies()) {
            if (e.captain) captain = &e;
        }
        const bool fighting = captain != nullptr && captain->alive() && captain->state != EnemyState::Idle;
        show(captain_panel_, fighting);
        if (fighting) set_value(captain_bar_, captain->hp / captain->max_hp);

        for (const PlayerEvent e : g.events()) {
            if (const std::string_view m = message_for(e); !m.empty()) say(m);
        }
        message_left_ = std::max(0.0f, message_left_ - dt);
        show(message_panel_, message_left_ > 0.0f);
    }

    void say(std::string_view text, float seconds = 3.0f) {
        set_text(message_, std::string(text));
        message_left_ = seconds;
    }

    void open_menu(bool open) {
        if (ui_ == nullptr) return;
        show(menu_, open);
        set_text(menu_note_, "");
        ui_->input_router().set_focus(ui_->tree(), open ? buttons_[0] : stratum::ui::UiNodeId{});
    }

    // Keys and gamepad need a selected button. It can be selected only after the menu has been laid out once.
    void keep_menu_focus() {
        if (ui_ != nullptr && !ui_->input_router().focused_node().is_valid()) {
            ui_->input_router().set_focus(ui_->tree(), buttons_[0]);
        }
    }

    // One line in the pause menu, for the result of saving or loading.
    void menu_note(std::string_view text) { set_text(menu_note_, std::string(text)); }

    // What the player reads when something happens. Empty for events that speak for themselves.
    [[nodiscard]] static std::string_view message_for(PlayerEvent e) noexcept {
        switch (e) {
            case PlayerEvent::RiverCrossed: return "Checkpoint: the river crossing";
            case PlayerEvent::GateBreached: return "The barricade is down";
            case PlayerEvent::Parried: return "Parried! Strike back now";
            case PlayerEvent::CaptainDefeated: return "The captain is defeated";
            case PlayerEvent::ShrineSealed: return "Sealed until barricade and captain fall";
            case PlayerEvent::ShrineActivated: return "Victory! The shrine is awake";
            case PlayerEvent::Died: return "You have fallen";
            default: return "";
        }
    }

private:
    static constexpr float kCompassWidth = 496.0f;
    static constexpr float kMarkerWidth = 8.0f;
    static constexpr float kMenuText = 476.0f;

    void build_menu(MenuActions actions) {
        using namespace stratum::ui;
        menu_ = panel("PauseMenu", {0.5f, 0.5f}, {0.0f, 0.0f}, {kMenuText + 24.0f, 372.0f});
        if (UiNode* n = ui_->tree().get(menu_)) {
            n->layout.z_order = 10;
            n->layout.gap = 8.0f;
        }
        set_text(label("PauseTitle", menu_, 20.0f, kMenuText), "Paused");
        const std::array<std::pair<const char*, std::function<void()>>, 4> entries{{
            {"Resume", std::move(actions.resume)},
            {"Save", std::move(actions.save)},
            {"Load", std::move(actions.load)},
            {"Quit", std::move(actions.quit)},
        }};
        for (size_t i = 0u; i < entries.size(); ++i) {
            buttons_[i] = ui_->tree().create_button(std::string("Pause") + entries[i].first, entries[i].first, menu_);
            if (UiNode* n = ui_->tree().get(buttons_[i])) {
                n->layout.size = {kMenuText, 32.0f};
                n->on_click = [action = entries[i].second](UiNodeId) { action(); };
            }
        }
        for (size_t i = 0u; i < buttons_.size(); ++i) {
            if (UiNode* n = ui_->tree().get(buttons_[i])) {
                n->neighbors.up = buttons_[(i + buttons_.size() - 1u) % buttons_.size()];
                n->neighbors.down = buttons_[(i + 1u) % buttons_.size()];
            }
        }
        menu_note_ = label("PauseNote", menu_, 13.0f, kMenuText);
        constexpr std::array<const char*, 5> kHelp{
            "W A S D  move        Mouse  look",
            "Shift  sprint        Space  jump",
            "Left click  light attack    Right click  heavy attack",
            "Q  parry just before a hit  Left Ctrl  dodge",
            "E  activate          Esc  pause",
        };
        for (const char* line : kHelp) {
            const UiNodeId id = label("PauseHelp", menu_, 12.0f, kMenuText);
            set_text(id, line);
            if (UiNode* n = ui_->tree().get(id)) n->style.text_color = UiColor::from_rgba8(176, 190, 210, 255);
        }
        show(menu_, false);
    }

    // The same point of the panel and of the screen is used as anchor: {0.5, 1} is the middle of the lower edge.
    [[nodiscard]] stratum::ui::UiNodeId panel(const char* name, stratum::Float2 anchor, stratum::Float2 offset,
                                              stratum::Float2 size) {
        using namespace stratum::ui;
        const UiNodeId id = ui_->tree().create_panel(name);
        if (UiNode* n = ui_->tree().get(id)) {
            n->layout.anchor_min = anchor;
            n->layout.anchor_max = anchor;
            n->layout.pivot = anchor;
            n->layout.offset_min = offset;
            n->layout.size = size;
            n->layout.padding = UiEdges::all(12.0f);
            n->layout.flex_direction = FlexDirection::Column;
            n->layout.gap = 6.0f;
            n->style.bg_color = UiColor::from_rgba8(12, 16, 24, 190);
            n->style.border_color = UiColor::from_rgba8(110, 124, 146, 160);
            n->style.border_width = 1.0f;
        }
        return id;
    }

    [[nodiscard]] stratum::ui::UiNodeId label(const char* name, stratum::ui::UiNodeId parent, float font, float width) {
        const stratum::ui::UiNodeId id = ui_->tree().create_label(name, "", font, parent);
        if (stratum::ui::UiNode* n = ui_->tree().get(id)) n->layout.size = {width, font + 4.0f};
        return id;
    }

    [[nodiscard]] stratum::ui::UiNodeId bar(const char* name, stratum::ui::UiNodeId parent, float width, float height,
                                            stratum::ui::UiColor color) {
        const stratum::ui::UiNodeId id = ui_->tree().create_progress_bar(name, 1.0f, parent);
        if (stratum::ui::UiNode* n = ui_->tree().get(id)) {
            n->layout.size = {width, height};
            n->style.fill_color = color;
        }
        return id;
    }

    void set_text(stratum::ui::UiNodeId id, std::string text) {
        if (ui_ == nullptr) return;
        if (stratum::ui::UiNode* n = ui_->tree().get(id)) n->text = std::move(text);
    }
    void set_value(stratum::ui::UiNodeId id, float value) {
        if (stratum::ui::UiNode* n = ui_->tree().get(id)) n->value = std::clamp(value, 0.0f, 1.0f);
    }
    void show(stratum::ui::UiNodeId id, bool visible) {
        if (stratum::ui::UiNode* n = ui_->tree().get(id)) n->visible = visible;
    }

    stratum::ui::UiContext* ui_ = nullptr;
    stratum::ui::UiNodeId hp_bar_{};
    stratum::ui::UiNodeId stamina_bar_{};
    stratum::ui::UiNodeId objective_{};
    stratum::ui::UiNodeId distance_{};
    stratum::ui::UiNodeId compass_{};
    stratum::ui::UiNodeId marker_{};
    stratum::ui::UiNodeId captain_panel_{};
    stratum::ui::UiNodeId captain_bar_{};
    stratum::ui::UiNodeId message_panel_{};
    stratum::ui::UiNodeId message_{};
    stratum::ui::UiNodeId menu_{};
    stratum::ui::UiNodeId menu_note_{};
    std::array<stratum::ui::UiNodeId, 4> buttons_{};
    float message_left_ = 0.0f;
};

} // namespace frontiers
