#pragma once

#include "stratum/assets/asset_meta.hpp"
#include "stratum/core/error.hpp"

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::assets {

// ============================================================================
// Pure C++23 FIPS 180-4 SHA-256 (zero external crypto dependencies)
// ============================================================================

struct Sha256Digest {
    std::array<uint8_t, 32> bytes{};

    constexpr bool operator==(const Sha256Digest&) const = default;
    constexpr auto operator<=>(const Sha256Digest&) const = default;

    [[nodiscard]] bool is_zero() const noexcept;
    [[nodiscard]] std::string to_hex() const;
};

class Sha256Hasher {
public:
    Sha256Hasher() noexcept { reset(); }

    void reset() noexcept;
    void update(const void* data, size_t size) noexcept;
    void update(std::string_view text) noexcept;
    void update_u8(uint8_t v) noexcept;
    void update_u32_le(uint32_t v) noexcept;
    void update_u64_le(uint64_t v) noexcept;
    void update_length_prefixed(std::string_view text) noexcept;

    [[nodiscard]] Sha256Digest finalize() noexcept;
    [[nodiscard]] std::string finalize_hex();

private:
    void transform_block(const uint8_t block[64]) noexcept;

    uint32_t state_[8]{};
    uint64_t total_bytes_ = 0ULL;
    uint8_t buffer_[64]{};
    size_t buffer_len_ = 0u;
    bool finalized_ = false;
    Sha256Digest cached_digest_{};
};

[[nodiscard]] Sha256Digest sha256_bytes(const void* data, size_t size) noexcept;
[[nodiscard]] std::string sha256_hex(const void* data, size_t size);
[[nodiscard]] std::string sha256_hex(std::string_view text);
[[nodiscard]] Result<std::string> sha256_file_hex(const std::filesystem::path& path);
[[nodiscard]] bool is_valid_sha256_hex(std::string_view hex) noexcept;

// ============================================================================
// Content-Addressed Asset Dependency Graph & Diagnostics (P1 Rank 10)
// ============================================================================

inline constexpr uint32_t kDependencyGraphSchemaVersion = 1u;

struct AssetDependencyEdge {
    std::string field;      // referencing field (e.g. "material.albedo_tex", "prefab_instance.prefab", "override.material_graph")
    std::string raw_uri;    // raw URI string in the referencing source file
    std::string target_uri; // canonical project-relative URI if resolved, else empty
    bool resolved = false;

    // Optional byte span of the raw URI literal inside the referencing text file (excluding quotes),
    // enabling 100% lossless URI rewriting during cooking without depending on stratum_scene.
    size_t span_begin = 0u;
    size_t span_end = 0u;
    bool has_span = false;
};

struct AssetDependencyNode {
    std::string uri;                    // canonical project-relative POSIX path
    std::string asset_id;               // persistent UUID (from .stmeta if present, else deterministic SHA-256 UUID)
    std::filesystem::path abs_path;     // canonical/absolute on-disk path
    AssetType type = AssetType::Unknown;
    uint64_t file_size_bytes = 0ULL;
    std::string content_sha256;         // 64-char lowercase hex SHA-256 of raw file bytes
    std::string import_settings_sha256; // 64-char lowercase hex SHA-256 of effective import settings
    std::string transitive_sha256;      // 64-char lowercase hex bottom-up transitive SHA-256
    bool is_root = false;               // true if explicitly designated as a root scene/asset
    bool reachable_from_roots = false;  // true if reachable from at least one root asset
    AssetMeta effective_meta{};         // loaded .stmeta or canonical defaults with any overrides applied

    std::vector<AssetDependencyEdge> edges;      // deterministic edge list
    std::vector<std::string> dependencies;       // sorted unique resolved direct child URIs
    std::vector<std::string> reverse_dependents; // sorted unique direct parent URIs
};

struct MissingDependencyDiagnostic {
    std::string referencing_uri; // canonical URI of the referencing asset
    std::string field;           // exact referencing field name
    std::string missing_uri;     // unresolved URI string
};

struct DependencyCycleDiagnostic {
    std::vector<std::string> path; // exact closed cycle path e.g. ["a.stprefab", "b.stprefab", "a.stprefab"]
};

struct AssetDependencyDiagnostics {
    std::vector<DependencyCycleDiagnostic> cycles;
    std::vector<MissingDependencyDiagnostic> missing_dependencies;
    std::vector<std::string> orphan_assets; // sorted project assets unreachable from root_uris
    std::vector<std::string> warnings;

    [[nodiscard]] bool has_cycles() const noexcept { return !cycles.empty(); }
    [[nodiscard]] bool has_missing_dependencies() const noexcept { return !missing_dependencies.empty(); }
    [[nodiscard]] bool has_orphans() const noexcept { return !orphan_assets.empty(); }
    [[nodiscard]] bool is_clean() const noexcept { return cycles.empty() && missing_dependencies.empty(); }
};

struct DependencyGraphBuildOptions {
    std::filesystem::path project_root;
    std::vector<std::filesystem::path> root_assets;  // root .stscene / .stworld / .stpartition / asset paths
    std::vector<std::filesystem::path> exclude_dirs; // directories to skip (e.g. out_dir, cache_dir)
    bool scan_project_for_orphans = true;            // discover all assets under project_root for orphan/reverse queries
    bool auto_discover_scenes_if_empty = true;       // if root_assets is empty, use all .stscene under project_root
    std::optional<TextureCompression> compression_override; // folded into texture import_settings_sha256
};

class AssetDependencyGraph {
public:
    AssetDependencyGraph() = default;

    // Builds the full content-addressed SHA-256 dependency graph, computes canonical bottom-up
    // transitive_sha256 hashes, deterministic topological order (leaves first), cycle diagnostics,
    // missing reference diagnostics, orphan assets, and reverse dependency indices.
    // Read-only on the source project tree (never mutates or creates .stmeta files).
    [[nodiscard]] static Result<AssetDependencyGraph> build(const DependencyGraphBuildOptions& options);

    [[nodiscard]] const std::filesystem::path& project_root() const noexcept { return project_root_; }
    [[nodiscard]] const std::vector<std::string>& root_uris() const noexcept { return root_uris_; }
    [[nodiscard]] const std::vector<AssetDependencyNode>& nodes() const noexcept { return nodes_; }
    [[nodiscard]] const AssetDependencyDiagnostics& diagnostics() const noexcept { return diagnostics_; }
    [[nodiscard]] const std::vector<std::string>& topological_order() const noexcept { return topological_order_; }

    [[nodiscard]] size_t node_count() const noexcept { return nodes_.size(); }
    [[nodiscard]] size_t edge_count() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

    // Lookup by canonical project-relative URI, relative/absolute path, or asset://<uuid>
    [[nodiscard]] const AssetDependencyNode* find_node(std::string_view uri_or_path) const;

    // Direct dependencies (children) & transitive dependencies of `uri`
    [[nodiscard]] std::vector<std::string> direct_dependencies(std::string_view uri_or_path) const;
    [[nodiscard]] std::vector<std::string> transitive_dependencies(std::string_view uri_or_path) const;

    // Reverse dependency / impact analysis (cycle-safe, deterministically sorted)
    [[nodiscard]] std::vector<std::string> reverse_dependents(std::string_view uri_or_path) const;
    [[nodiscard]] std::vector<std::string> transitive_dependents(std::string_view uri_or_path) const;

    // Deterministic topological order restricted to reachable nodes from root_uris (leaves first)
    [[nodiscard]] std::vector<std::string> reachable_topological_order() const;

    // Deterministic JSON serialization & strict parser (round-trip canonical)
    [[nodiscard]] std::string to_json(int indent = 2) const;
    [[nodiscard]] static Result<AssetDependencyGraph> from_json(std::string_view json_text);

    // Helper for computing canonical import_settings_sha256 from effective AssetMeta
    [[nodiscard]] static std::string compute_import_settings_sha256(const AssetMeta& meta);

    // Helper for computing canonical bottom-up transitive_sha256 given node fields & sorted (child_uri, child_transitive_sha256)
    [[nodiscard]] static std::string compute_node_transitive_sha256(
        std::string_view uri,
        AssetType type,
        std::string_view content_sha256,
        std::string_view import_settings_sha256,
        const std::vector<std::pair<std::string, std::string>>& sorted_child_hashes);

    // Helper to infer project root directory from one or more scene/asset paths
    [[nodiscard]] static std::filesystem::path infer_project_root(
        const std::vector<std::filesystem::path>& asset_paths);

private:
    std::filesystem::path project_root_;
    std::vector<std::string> root_uris_;
    std::vector<AssetDependencyNode> nodes_;
    std::unordered_map<std::string, size_t> uri_to_index_;
    std::unordered_map<std::string, size_t> asset_id_to_index_;
    std::vector<std::string> topological_order_;
    AssetDependencyDiagnostics diagnostics_{};
};

// Convenience free functions for JSON serialization/parsing
[[nodiscard]] std::string serialize_dependency_graph_json(const AssetDependencyGraph& graph, int indent = 2);
[[nodiscard]] Result<AssetDependencyGraph> parse_dependency_graph_json(std::string_view json_text);

// Extracts raw (field, uri, span) references from a single asset file without requiring stratum_scene.
[[nodiscard]] Result<std::vector<AssetDependencyEdge>> extract_asset_file_references(
    const std::filesystem::path& file_path,
    AssetType type_hint = AssetType::Unknown);

} // namespace stratum::assets
