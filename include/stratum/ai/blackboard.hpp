#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace stratum::ai {

enum class BlackboardValueType : uint8_t {
    None = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    Vec3 = 4,
    Entity = 5,
    String = 6,
};

struct BlackboardValue {
    std::variant<std::monostate, bool, int32_t, float, Vec3, ecs::Entity, std::string> data{};

    [[nodiscard]] BlackboardValueType type() const noexcept {
        return static_cast<BlackboardValueType>(data.index());
    }

    [[nodiscard]] bool is_none() const noexcept { return type() == BlackboardValueType::None; }
    [[nodiscard]] bool is_bool() const noexcept { return type() == BlackboardValueType::Bool; }
    [[nodiscard]] bool is_int() const noexcept { return type() == BlackboardValueType::Int; }
    [[nodiscard]] bool is_float() const noexcept { return type() == BlackboardValueType::Float; }
    [[nodiscard]] bool is_vec3() const noexcept { return type() == BlackboardValueType::Vec3; }
    [[nodiscard]] bool is_entity() const noexcept { return type() == BlackboardValueType::Entity; }
    [[nodiscard]] bool is_string() const noexcept { return type() == BlackboardValueType::String; }

    [[nodiscard]] static BlackboardValue make_bool(bool v) noexcept { return BlackboardValue{v}; }
    [[nodiscard]] static BlackboardValue make_int(int32_t v) noexcept { return BlackboardValue{v}; }
    [[nodiscard]] static BlackboardValue make_float(float v) noexcept { return BlackboardValue{v}; }
    [[nodiscard]] static BlackboardValue make_vec3(Vec3 v) noexcept { return BlackboardValue{v}; }
    [[nodiscard]] static BlackboardValue make_entity(ecs::Entity v) noexcept { return BlackboardValue{v}; }
    [[nodiscard]] static BlackboardValue make_string(std::string v) { return BlackboardValue{std::move(v)}; }

    [[nodiscard]] bool operator==(const BlackboardValue& other) const noexcept;
};

// Pure-CPU typed key-value Blackboard with deterministic ordered iteration,
// dirty-flag change tracking, MemoryTag::AI accounting, and Rank 19 .stsave / JSON serialization.
class Blackboard {
public:
    struct Entry {
        BlackboardValue value{};
        bool dirty = false;
        uint64_t version = 0u;
    };

    using EntityToPersistentFn = std::function<scene::EntityId(ecs::Entity)>;
    using PersistentToEntityFn = std::function<ecs::Entity(scene::EntityId)>;

    Blackboard() = default;
    ~Blackboard();

    Blackboard(const Blackboard& other);
    Blackboard& operator=(const Blackboard& other);
    Blackboard(Blackboard&& other) noexcept;
    Blackboard& operator=(Blackboard&& other) noexcept;

    // Typed setters (reject empty key or NaN/Inf float/Vec3 and return false without mutating).
    bool set_bool(std::string_view key, bool value);
    bool set_int(std::string_view key, int32_t value);
    bool set_float(std::string_view key, float value);
    bool set_vec3(std::string_view key, Vec3 value);
    bool set_entity(std::string_view key, ecs::Entity value);
    bool set_string(std::string_view key, std::string_view value);
    bool set(std::string_view key, const BlackboardValue& value);

    // Typed getters
    [[nodiscard]] std::optional<bool> get_bool(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<int32_t> get_int(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<float> get_float(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<Vec3> get_vec3(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<ecs::Entity> get_entity(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<std::string_view> get_string(std::string_view key) const noexcept;
    [[nodiscard]] const BlackboardValue* find(std::string_view key) const noexcept;

    [[nodiscard]] bool has(std::string_view key) const noexcept;
    [[nodiscard]] BlackboardValueType type_of(std::string_view key) const noexcept;
    bool erase(std::string_view key);
    void clear() noexcept;

    // Dirty flag & observer tracking
    [[nodiscard]] bool is_dirty(std::string_view key) const noexcept;
    [[nodiscard]] bool any_dirty() const noexcept;
    [[nodiscard]] std::vector<std::string> dirty_keys() const;
    void clear_dirty(std::string_view key) noexcept;
    void clear_all_dirty() noexcept;

    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] uint64_t change_counter() const noexcept { return change_counter_; }
    [[nodiscard]] const std::map<std::string, Entry, std::less<>>& entries() const noexcept {
        return entries_;
    }

    // Deterministic 64-bit FNV-1a hash over all sorted entries & values.
    // When `world` is provided, Entity values are hashed by persistent ID / name rather than raw slot indices.
    [[nodiscard]] uint64_t compute_hash(const ecs::World* world = nullptr) const noexcept;

    // Lossless JSON serialization (maps Entity values via optional persistent-ID resolver).
    [[nodiscard]] scene::JsonValue to_json(const EntityToPersistentFn& to_id = {}) const;
    [[nodiscard]] Status from_json(const scene::JsonValue& json, const PersistentToEntityFn& from_id = {});

    // Rank 19 .stsave / .stsave.json direct snapshot conversion.
    void to_save_entries(std::vector<scene::SaveBlackboardEntry>& out,
                         const EntityToPersistentFn& to_id = {}) const;
    void from_save_entries(const std::vector<scene::SaveBlackboardEntry>& entries,
                           const PersistentToEntityFn& from_id = {});

    [[nodiscard]] bool operator==(const Blackboard& other) const noexcept;

private:
    void sync_tracked_bytes() noexcept;
    void release_tracked_bytes() noexcept;

    std::map<std::string, Entry, std::less<>> entries_;
    uint64_t change_counter_ = 0u;
    size_t tracked_bytes_ = 0u;
};

[[nodiscard]] std::string_view blackboard_type_name(BlackboardValueType type) noexcept;
[[nodiscard]] bool parse_blackboard_type(std::string_view sv, BlackboardValueType& out) noexcept;

} // namespace stratum::ai
