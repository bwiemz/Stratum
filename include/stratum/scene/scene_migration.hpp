#pragma once

#include "stratum/core/error.hpp"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>

namespace stratum::scene {

struct SceneDocument;

inline constexpr uint32_t kMinSceneSchemaVersion = 1u;
inline constexpr uint32_t kCurrentSceneSchemaVersion = 2u;

// 128-bit persistent entity / prefab-instance identifier (RFC 4122 UUID representation).
// Deterministic derivation ensures stable ECS handles across renames, reparents, reloads,
// prefab edits, and standalone builds.
struct EntityId {
    uint64_t hi = 0;
    uint64_t lo = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return hi != 0 || lo != 0;
    }

    constexpr bool operator==(const EntityId&) const = default;
    constexpr auto operator<=>(const EntityId&) const = default;

    // Canonical lowercase RFC 4122 string: "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
    [[nodiscard]] std::string to_string() const;

    // Parses canonical 36-char hyphenated UUID or 32-char hex UUID.
    [[nodiscard]] static Result<EntityId> parse(std::string_view text);

    // Generates a unique non-zero UUIDv4 (thread-safe).
    [[nodiscard]] static EntityId generate() noexcept;

    // Deterministic non-zero UUID from two 64-bit seeds.
    [[nodiscard]] static EntityId from_seed(uint64_t seed_hi, uint64_t seed_lo) noexcept;

    // Deterministic non-zero UUID from domain + path/name string.
    [[nodiscard]] static EntityId from_path(std::string_view domain, std::string_view path) noexcept;

    // Deterministic non-zero derived UUID: hash(instance_or_parent_id, local_id).
    [[nodiscard]] static EntityId derive(EntityId parent_or_instance, EntityId local_id) noexcept;
};

static_assert(sizeof(EntityId) == 16);
static_assert(std::is_trivially_copyable_v<EntityId>);

struct MigrationReport {
    uint32_t from_version = kMinSceneSchemaVersion;
    uint32_t to_version = kCurrentSceneSchemaVersion;
    uint32_t assigned_entity_ids = 0;
    uint32_t assigned_instance_ids = 0;
    bool migrated = false;
};

// Runs sequential schema up-migrators (v1 -> v2 -> ... -> kCurrentSceneSchemaVersion).
// - Preserves all explicit valid EntityIds.
// - Deterministically assigns persistent EntityIds to entities / prefab instances lacking one.
// - Rejects schema_version == 0 (ValidationError) and schema_version > kCurrentSceneSchemaVersion (Unsupported).
[[nodiscard]] Result<MigrationReport> migrate_scene_document(SceneDocument& doc);

// Ensures every entity and prefab instance in a v2 SceneDocument has a unique non-zero EntityId
// (deterministically derived if absent) without overwriting explicit IDs.
void ensure_scene_entity_ids(SceneDocument& doc);

} // namespace stratum::scene

namespace std {

template <>
struct hash<stratum::scene::EntityId> {
    size_t operator()(const stratum::scene::EntityId& id) const noexcept {
        const uint64_t h = id.hi ^ (id.lo + 0x9E3779B97F4A7C15ULL + (id.hi << 6) + (id.hi >> 2));
        return static_cast<size_t>(h);
    }
};

} // namespace std
