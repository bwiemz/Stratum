#include "stratum/scene/scene_migration.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/scene/scene.hpp"

#include <atomic>
#include <chrono>
#include <format>
#include <random>
#include <unordered_set>

namespace stratum::scene {

namespace {

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

EntityId finalize_uuid_bits(uint64_t hi, uint64_t lo) noexcept {
    // Stamp RFC 4122 version 4 and variant 1 bits so every generated/derived EntityId
    // is non-zero and conforms to canonical UUID formatting.
    hi = (hi & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    lo = (lo & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
    return EntityId{hi, lo};
}

uint64_t fnv1a_extend(uint64_t seed, std::string_view sv) noexcept {
    return hash_bytes(sv.data(), sv.size(), seed);
}

uint64_t fnv1a_extend_u64(uint64_t seed, uint64_t v) noexcept {
    return hash_bytes(&v, sizeof(v), seed);
}

EntityId assign_unique_deterministic_id(std::string_view domain,
                                        std::string_view base_key,
                                        std::unordered_set<EntityId>& used_ids) {
    EntityId candidate = EntityId::from_path(domain, base_key);
    if (used_ids.insert(candidate).second) {
        return candidate;
    }
    uint32_t salt = 1;
    while (true) {
        candidate = EntityId::from_path(domain, std::format("{}#{}", base_key, salt++));
        if (used_ids.insert(candidate).second) {
            return candidate;
        }
    }
}

} // namespace

std::string EntityId::to_string() const {
    const uint32_t a = static_cast<uint32_t>((hi >> 32) & 0xFFFFFFFFULL);
    const uint16_t b = static_cast<uint16_t>((hi >> 16) & 0xFFFFULL);
    const uint16_t c = static_cast<uint16_t>(hi & 0xFFFFULL);
    const uint16_t d = static_cast<uint16_t>((lo >> 48) & 0xFFFFULL);
    const uint64_t e = lo & 0x0000FFFFFFFFFFFFULL;
    return std::format("{:08x}-{:04x}-{:04x}-{:04x}-{:012x}", a, b, c, d, e);
}

Result<EntityId> EntityId::parse(std::string_view text) {
    if (text.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Empty EntityId string"));
    }

    char hex[32]{};
    size_t n = 0;
    if (text.size() == 36) {
        if (text[8] != '-' || text[13] != '-' || text[18] != '-' || text[23] != '-') {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Malformed UUID hyphen layout: " + std::string(text)));
        }
        for (size_t i = 0; i < 36; ++i) {
            if (i == 8 || i == 13 || i == 18 || i == 23) continue;
            if (hex_nibble(text[i]) < 0) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Invalid hex character in EntityId: " + std::string(text)));
            }
            hex[n++] = text[i];
        }
    } else if (text.size() == 32) {
        for (size_t i = 0; i < 32; ++i) {
            if (hex_nibble(text[i]) < 0) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Invalid hex character in EntityId: " + std::string(text)));
            }
            hex[n++] = text[i];
        }
    } else {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "EntityId must be 32 or 36 characters: " + std::string(text)));
    }

    uint64_t hi_val = 0;
    uint64_t lo_val = 0;
    for (size_t i = 0; i < 16; ++i) {
        hi_val = (hi_val << 4) | static_cast<uint64_t>(hex_nibble(hex[i]));
    }
    for (size_t i = 16; i < 32; ++i) {
        lo_val = (lo_val << 4) | static_cast<uint64_t>(hex_nibble(hex[i]));
    }
    return EntityId{hi_val, lo_val};
}

EntityId EntityId::generate() noexcept {
    static std::atomic<uint64_t> s_counter{1};
    const uint64_t seq = s_counter.fetch_add(1, std::memory_order_relaxed);
    const uint64_t now = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());

    thread_local uint64_t tls_seed = []() noexcept -> uint64_t {
        try {
            std::random_device rd;
            return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        } catch (...) {
            return 0xC6BC279692B5C323ULL;
        }
    }();

    uint64_t s1 = tls_seed ^ (seq * 0x9E3779B97F4A7C15ULL) ^ now;
    uint64_t s2 = (tls_seed + 0xBF58476D1CE4E5B9ULL) ^ (seq * 0x94D049BB133111EBULL);
    const uint64_t hi = splitmix64(s1);
    const uint64_t lo = splitmix64(s2);
    tls_seed = s1 ^ (lo << 1);
    return finalize_uuid_bits(hi, lo);
}

EntityId EntityId::from_seed(uint64_t seed_hi, uint64_t seed_lo) noexcept {
    uint64_t a = seed_hi ^ 0xA0761D6478BD642FULL;
    uint64_t b = seed_lo ^ 0xE7037ED1A0B428DBULL;
    const uint64_t hi = splitmix64(a) ^ splitmix64(b);
    const uint64_t lo = splitmix64(b) ^ splitmix64(a);
    return finalize_uuid_bits(hi, lo);
}

EntityId EntityId::from_path(std::string_view domain, std::string_view path) noexcept {
    uint64_t h1 = kFnv1a64OffsetBasis;
    h1 = fnv1a_extend(h1, domain);
    h1 = fnv1a_extend_u64(h1, 0x1F2E3D4C5B6A7988ULL);
    h1 = fnv1a_extend(h1, path);

    uint64_t h2 = 0x517CC1B727220A95ULL;
    h2 = fnv1a_extend(h2, path);
    h2 = fnv1a_extend_u64(h2, static_cast<uint64_t>(domain.size()));
    h2 = fnv1a_extend(h2, domain);
    h2 = fnv1a_extend_u64(h2, static_cast<uint64_t>(path.size()));

    return from_seed(h1, h2);
}

EntityId EntityId::derive(EntityId parent_or_instance, EntityId local_id) noexcept {
    uint64_t h1 = kFnv1a64OffsetBasis;
    h1 = fnv1a_extend_u64(h1, parent_or_instance.hi);
    h1 = fnv1a_extend_u64(h1, parent_or_instance.lo);
    h1 = fnv1a_extend_u64(h1, local_id.hi);
    h1 = fnv1a_extend_u64(h1, local_id.lo);

    uint64_t h2 = 0x9E3779B97F4A7C15ULL;
    h2 = fnv1a_extend_u64(h2, local_id.lo ^ 0xD6E8FEB86659FD93ULL);
    h2 = fnv1a_extend_u64(h2, parent_or_instance.hi ^ 0xA5A3564E27F8862DULL);
    h2 = fnv1a_extend_u64(h2, local_id.hi);
    h2 = fnv1a_extend_u64(h2, parent_or_instance.lo);

    return from_seed(h1, h2);
}

void ensure_scene_entity_ids(SceneDocument& doc) {
    std::unordered_set<EntityId> used_ids;
    used_ids.reserve(doc.entities.size() + doc.prefab_instances.size());

    for (const SceneEntity& e : doc.entities) {
        if (e.id.is_valid()) {
            used_ids.insert(e.id);
        }
    }
    for (const ScenePrefabInstance& pi : doc.prefab_instances) {
        if (pi.instance_id.is_valid()) {
            used_ids.insert(pi.instance_id);
        }
    }

    const std::string ent_domain = "stratum.scene.entity:" + doc.name;
    for (size_t i = 0; i < doc.entities.size(); ++i) {
        SceneEntity& e = doc.entities[i];
        if (!e.id.is_valid()) {
            const std::string key = e.name.empty() ? std::format("__entity_{}", i) : e.name;
            e.id = assign_unique_deterministic_id(ent_domain, key, used_ids);
        }
    }

    const std::string inst_domain = "stratum.scene.prefab_inst:" + doc.name;
    for (size_t i = 0; i < doc.prefab_instances.size(); ++i) {
        ScenePrefabInstance& pi = doc.prefab_instances[i];
        if (!pi.instance_id.is_valid()) {
            const std::string key = pi.name.empty()
                ? std::format("__prefab_inst_{}", i)
                : pi.name;
            pi.instance_id = assign_unique_deterministic_id(inst_domain, key, used_ids);
        }
    }
}

Result<MigrationReport> migrate_scene_document(SceneDocument& doc) {
    if (doc.schema_version == 0) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Invalid scene schema version 0 (minimum supported is 1)"));
    }
    if (doc.schema_version > kCurrentSceneSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported scene schema version {} (engine supports up to version {})",
                        doc.schema_version, kCurrentSceneSchemaVersion)));
    }

    MigrationReport report{};
    report.from_version = doc.schema_version;
    report.to_version = doc.schema_version;

    // Sequential up-migration pipeline
    while (doc.schema_version < kCurrentSceneSchemaVersion) {
        if (doc.schema_version == 1u) {
            std::unordered_set<EntityId> used_ids;
            used_ids.reserve(doc.entities.size() + doc.prefab_instances.size());

            for (const SceneEntity& e : doc.entities) {
                if (e.id.is_valid()) {
                    used_ids.insert(e.id);
                }
            }
            for (const ScenePrefabInstance& pi : doc.prefab_instances) {
                if (pi.instance_id.is_valid()) {
                    used_ids.insert(pi.instance_id);
                }
            }

            const std::string ent_domain = "stratum.scene.entity:" + doc.name;
            for (size_t i = 0; i < doc.entities.size(); ++i) {
                SceneEntity& e = doc.entities[i];
                if (!e.id.is_valid()) {
                    const std::string key = e.name.empty() ? std::format("__entity_{}", i) : e.name;
                    e.id = assign_unique_deterministic_id(ent_domain, key, used_ids);
                    ++report.assigned_entity_ids;
                }
            }

            const std::string inst_domain = "stratum.scene.prefab_inst:" + doc.name;
            for (size_t i = 0; i < doc.prefab_instances.size(); ++i) {
                ScenePrefabInstance& pi = doc.prefab_instances[i];
                if (!pi.instance_id.is_valid()) {
                    const std::string key = pi.name.empty()
                        ? std::format("__prefab_inst_{}", i)
                        : pi.name;
                    pi.instance_id = assign_unique_deterministic_id(inst_domain, key, used_ids);
                    ++report.assigned_instance_ids;
                }
            }

            doc.schema_version = 2u;
            report.to_version = 2u;
            report.migrated = true;
        }
    }

    return report;
}

} // namespace stratum::scene
