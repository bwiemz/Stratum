#pragma once

#include "stratum/core/error.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/scene/world_partition.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::world {

inline constexpr uint32_t kCollabWorldSchemaVersion = 1u;
inline constexpr uint32_t kCollabLayerSchemaVersion = 1u;
inline constexpr uint32_t kCollabLeaseSchemaVersion = 1u;
inline constexpr size_t kMaxCollabJsonBytes = 32u * 1024u * 1024u;
inline constexpr size_t kMaxCollabSegmentLen = 128u;
inline constexpr size_t kMaxCollabLayersPerCell = 64u;
inline constexpr uint64_t kDefaultLeaseTtlMs = 300000ULL;
inline constexpr uint64_t kMinLeaseTtlMs = 100ULL;
inline constexpr uint64_t kMaxLeaseTtlMs = 86400000ULL;
inline constexpr int32_t kMinLayerPriority = -1000000;
inline constexpr int32_t kMaxLayerPriority = 1000000;

// Validates a safe collaborative identifier segment (cell_id, layer_name, entity_name, author_id, session_id).
// Rejects empty, > kMaxCollabSegmentLen, ".", "..", "/", "\", ":", whitespace, and control chars.
[[nodiscard]] bool is_valid_collab_segment(std::string_view segment) noexcept;

// Validates a safe relative POSIX sub-path (no absolute root, no "..", no "\\", no drive prefix, no control chars).
[[nodiscard]] bool is_safe_collab_relative_path(std::string_view rel_path) noexcept;

// Deterministic built-in layer priorities (lower priority applied first; higher priority overrides earlier layers).
[[nodiscard]] int32_t default_collab_layer_priority(std::string_view layer_name) noexcept;

// Current wall-clock Unix timestamp in milliseconds.
[[nodiscard]] uint64_t collab_now_epoch_ms() noexcept;

// ============================================================================
// Per-Entity & Per-Field Provenance Metadata
// ============================================================================

struct FieldProvenance {
    std::string field_path;
    std::string author_id;
    std::string layer_name;
    std::string cell_id;
    std::string revision; // Canonical "sha256:<64-lowercase-hex>"
    uint64_t updated_epoch_ms = 0ULL;

    bool operator==(const FieldProvenance&) const = default;
};

struct EntityProvenance {
    std::string entity_name;
    std::string author_id;
    std::string layer_name;
    std::string cell_id;
    std::string revision; // Canonical "sha256:<64-lowercase-hex>"
    uint64_t updated_epoch_ms = 0ULL;
    std::vector<FieldProvenance> fields; // Sorted by field_path

    bool operator==(const EntityProvenance&) const = default;
};

// ============================================================================
// Partitioned Layer Model (.stlayer + .stworld)
// ============================================================================

struct CollabLayerDocument {
    uint32_t schema_version = kCollabLayerSchemaVersion;
    std::string cell_id;
    std::string layer_name;
    int32_t layer_priority = 100;
    bool active = true;
    bool override_settings = false;
    std::string base_cell_path; // Relative POSIX path inside world_dir (e.g. "cells/cell_0_0.stscene")
    std::string author_id;
    std::string session_id;
    uint64_t updated_epoch_ms = 0ULL;
    std::string revision; // Canonical "sha256:<64-lowercase-hex>"
    std::vector<std::string> removed_entities;
    scene::SceneDocument scene{};
    std::vector<EntityProvenance> provenance; // Sorted by entity_name

    bool operator==(const CollabLayerDocument&) const = default;
};

struct CollabLayerSummary {
    std::string cell_id;
    std::string layer_name;
    std::string layer_path; // Relative POSIX path inside world_dir (e.g. "layers/cell_0_0/architecture.stlayer")
    int32_t layer_priority = 100;
    bool active = true;
    std::string revision;
    std::string author_id;
    uint64_t updated_epoch_ms = 0ULL;
    uint32_t entity_count = 0u;
    uint32_t removed_entity_count = 0u;

    bool operator==(const CollabLayerSummary&) const = default;
};

struct CollabWorldInitOptions {
    std::string layers_subdir = "layers";
    std::string leases_subdir = ".stratum_leases";
    bool create_default_layers_dir = true;
};

struct CollabWorldInfo {
    std::filesystem::path world_dir;
    std::filesystem::path world_manifest_path;
    std::filesystem::path partition_manifest_path;
    std::string world_name;
    std::string layers_subdir = "layers";
    std::string leases_subdir = ".stratum_leases";
    std::vector<std::string> cell_ids;
    std::vector<CollabLayerSummary> layers;
};

struct ComposedCellScene {
    std::string cell_id;
    std::filesystem::path cell_base_dir; // Parent directory of base cell .stscene (for WorldStreamer / instantiate_scene)
    scene::SceneDocument scene{};
    std::vector<std::string> applied_layers; // Ordered by (layer_priority ASC, layer_name ASC)
    std::unordered_map<std::string, EntityProvenance> entity_provenance;
    std::string composed_revision; // Canonical "sha256:<64-lowercase-hex>"
};

// ============================================================================
// Fine-Grained Kernel-Backed Lock Leases (CellLayer & Entity Scopes)
// ============================================================================

enum class LeaseScope : uint8_t {
    CellLayer = 0,
    Entity = 1,
};

[[nodiscard]] std::string_view lease_scope_to_string(LeaseScope scope) noexcept;
[[nodiscard]] bool parse_lease_scope(std::string_view text, LeaseScope& out) noexcept;

struct CollabLease {
    uint32_t schema_version = kCollabLeaseSchemaVersion;
    std::string lease_id;
    LeaseScope scope = LeaseScope::CellLayer;
    std::string cell_id;
    std::string layer_name;  // Required for CellLayer; optional layer scope for Entity
    std::string entity_name; // Empty for CellLayer; required for Entity
    std::string author_id;
    std::string session_id;
    uint64_t holder_pid = 0ULL;
    std::string holder_host;
    uint64_t acquired_epoch_ms = 0ULL;
    uint64_t renewed_epoch_ms = 0ULL;
    uint64_t expires_epoch_ms = 0ULL;
    uint64_t ttl_ms = kDefaultLeaseTtlMs;
    bool hold_kernel_lock = true;

    // Runtime inspection flags populated by list_leases()
    bool is_expired = false;
    bool owner_alive = false;
    bool is_active = true;

    bool operator==(const CollabLease&) const = default;
};

struct LeaseConflictInfo {
    std::string holder_author_id;
    std::string holder_session_id;
    std::string lease_id;
    LeaseScope scope = LeaseScope::CellLayer;
    std::string cell_id;
    std::string layer_name;
    std::string entity_name;
    uint64_t holder_pid = 0ULL;
    uint64_t expires_epoch_ms = 0ULL;
    std::string reason;
};

struct AcquireLeaseRequest {
    LeaseScope scope = LeaseScope::CellLayer;
    std::string cell_id;
    std::string layer_name;
    std::string entity_name;
    std::string author_id;
    std::string session_id;
    uint64_t ttl_ms = kDefaultLeaseTtlMs;
    // When true (default for live processes / MCP sessions), keeps an OS kernel flock/LockFileEx
    // handle open in-process so live-process ownership prevents lease theft even across TTL expiry.
    // Set false for short-lived one-shot CLI invocations that persist a TTL lease across commands.
    bool hold_kernel_lock = true;
};

struct RenewLeaseRequest {
    std::string lease_id;
    std::string author_id;
    std::string cell_id; // Optional acceleration hint
    uint64_t ttl_ms = kDefaultLeaseTtlMs;
};

struct ReleaseLeaseRequest {
    std::string lease_id;
    std::string author_id;
    std::string cell_id; // Optional acceleration hint
};

struct ListLeasesFilter {
    std::string cell_id;
    std::string layer_name;
    std::string author_id;
    bool active_only = false;
};

// Optional RAII guard releasing an acquired lease on destruction.
class CollabLeaseGuard {
public:
    CollabLeaseGuard() noexcept = default;
    CollabLeaseGuard(std::filesystem::path world_dir, CollabLease lease) noexcept;
    ~CollabLeaseGuard() noexcept;

    CollabLeaseGuard(const CollabLeaseGuard&) = delete;
    CollabLeaseGuard& operator=(const CollabLeaseGuard&) = delete;
    CollabLeaseGuard(CollabLeaseGuard&& other) noexcept;
    CollabLeaseGuard& operator=(CollabLeaseGuard&& other) noexcept;

    void release() noexcept;

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] const CollabLease& lease() const noexcept { return lease_; }

private:
    std::filesystem::path world_dir_;
    CollabLease lease_{};
    bool active_ = false;
};

// ============================================================================
// Multi-Author Concurrent Layer Merge & Conflict Resolution
// ============================================================================

enum class CollabCommitPolicy : uint8_t {
    FailOnConflict = 0, // Optimistic CAS: fail with Conflict if disk layer changed
    Merge3Way = 1,      // 3-way merge against base snapshot + remote disk layer
    ForceReplace = 2,   // Explicit caller-requested overwrite
};

[[nodiscard]] std::string_view collab_commit_policy_to_string(CollabCommitPolicy policy) noexcept;
[[nodiscard]] bool parse_collab_commit_policy(std::string_view text, CollabCommitPolicy& out) noexcept;

enum class ConflictResolutionChoice : uint8_t {
    AcceptLocal = 0,
    AcceptRemote = 1,
    ManualOverride = 2,
};

[[nodiscard]] std::string_view conflict_resolution_choice_to_string(ConflictResolutionChoice choice) noexcept;
[[nodiscard]] bool parse_conflict_resolution_choice(std::string_view text, ConflictResolutionChoice& out) noexcept;

struct CollabFieldConflict {
    std::string entity_name;
    std::string field_path;
    std::string base_value;
    std::string local_author;
    std::string local_value;
    std::string remote_author;
    std::string remote_value;

    bool operator==(const CollabFieldConflict&) const = default;
};

struct CollabConflictResolution {
    std::string entity_name;
    std::string field_path;
    ConflictResolutionChoice choice = ConflictResolutionChoice::AcceptLocal;
    scene::JsonValue manual_value{};
    std::optional<scene::SceneEntity> manual_entity;
};

struct CommitConflictInfo {
    bool is_lease_conflict = false;
    bool is_revision_conflict = false;
    bool is_merge_conflict = false;
    std::optional<LeaseConflictInfo> lease_conflict;
    scene::SaveConflictInfo revision_conflict{};
    std::vector<CollabFieldConflict> field_conflicts;
};

struct CommitLayerRequest {
    std::string cell_id;
    std::string layer_name;
    int32_t layer_priority = 0;
    bool has_explicit_priority = false;
    bool active = true;
    bool override_settings = false;
    std::string author_id;
    std::string session_id;
    std::string lease_id;
    scene::SceneDocument scene{};
    std::vector<std::string> removed_entities;
    scene::SceneWriteCondition condition = scene::SceneWriteCondition::must_be_absent();
    CollabCommitPolicy policy = CollabCommitPolicy::FailOnConflict;
    std::optional<scene::SceneDocument> base_scene;
    std::vector<CollabConflictResolution> resolutions;
};

struct CommitLayerResult {
    CollabLayerDocument layer{};
    std::filesystem::path layer_abs_path;
    std::string layer_rel_path;
    std::string previous_revision;
    bool merged = false;
    uint32_t resolved_conflict_count = 0u;
};

struct LayerMergeCheckResult {
    bool clean = true;
    bool remote_exists = false;
    std::string base_revision;
    std::string remote_revision;
    scene::SceneDocument merged_scene{};
    std::vector<EntityProvenance> merged_provenance;
    std::vector<CollabFieldConflict> conflicts;
};

// ============================================================================
// Core API
// ============================================================================

// Computes canonical deterministic "sha256:<64-lowercase-hex>" revision for a layer document.
[[nodiscard]] std::string compute_collab_layer_revision(const CollabLayerDocument& layer);

// Strict .stlayer JSON codec (exact decimal uint64_t integers, core::from_chars_fp, rejects unknown/duplicate
// keys, NaN/Inf, UBSan float/int overflows, and unsafe path segments).
[[nodiscard]] Status validate_collab_layer(const CollabLayerDocument& layer);
[[nodiscard]] std::string serialize_stlayer_json(const CollabLayerDocument& layer, int indent = 2);
[[nodiscard]] Result<CollabLayerDocument> parse_stlayer_json(std::string_view json_text);
[[nodiscard]] Status save_stlayer_atomic(const std::filesystem::path& path, const CollabLayerDocument& layer);
[[nodiscard]] Result<CollabLayerDocument> load_stlayer(const std::filesystem::path& path);

// Strict .stlease JSON codec (exact decimal uint64_t integers, zero double scientific notation).
[[nodiscard]] Status validate_collab_lease(const CollabLease& lease);
[[nodiscard]] std::string serialize_stlease_json(const CollabLease& lease, int indent = 2);
[[nodiscard]] Result<CollabLease> parse_stlease_json(std::string_view json_text);

// Initializes/upgrades a baked world directory (.stworld + .stpartition + cells/*.stscene) for
// multi-author collaborative authoring (idempotent, preserves existing PCG metadata, zero host paths).
[[nodiscard]] Result<CollabWorldInfo> init_collab_world(
    const std::filesystem::path& world_dir,
    const CollabWorldInitOptions& options = {});

// Inspects collaborative world status (cells and registered/discovered layers).
[[nodiscard]] Result<CollabWorldInfo> inspect_collab_world(const std::filesystem::path& world_dir);

// Fine-grained kernel-backed lock leases (CellLayer and Entity scopes; zero whole-world contention).
[[nodiscard]] Result<CollabLease> acquire_lease(
    const std::filesystem::path& world_dir,
    const AcquireLeaseRequest& request,
    LeaseConflictInfo* out_conflict = nullptr);

[[nodiscard]] Result<CollabLease> renew_lease(
    const std::filesystem::path& world_dir,
    const RenewLeaseRequest& request);

[[nodiscard]] Status release_lease(
    const std::filesystem::path& world_dir,
    const ReleaseLeaseRequest& request);

[[nodiscard]] Result<std::vector<CollabLease>> list_leases(
    const std::filesystem::path& world_dir,
    const ListLeasesFilter& filter = {});

// Releases all in-process kernel lease handles held for `world_dir` (or all worlds if empty).
// Useful for clean teardown in servers/tests.
void release_all_inproc_lease_handles(const std::filesystem::path& world_dir = {}) noexcept;

// Multi-author layer commit with optimistic CAS, 3-way merge, provenance tracking, conflict resolution,
// durable atomic writes, revision history archival, and world.stworld collab layer index sync.
[[nodiscard]] Result<CommitLayerResult> commit_layer(
    const std::filesystem::path& world_dir,
    const CommitLayerRequest& request,
    CommitConflictInfo* out_conflict = nullptr);

// Dry-run 3-way merge check against current disk layer without mutating disk.
[[nodiscard]] Result<LayerMergeCheckResult> check_layer_merge(
    const std::filesystem::path& world_dir,
    const CommitLayerRequest& request);

// Composes a cell's base .stscene + all active .stlayer files in deterministic (layer_priority, layer_name)
// order into a validated SceneDocument + per-entity/per-field provenance map ready for WorldStreamer & SimulationSession.
[[nodiscard]] Result<ComposedCellScene> compose_cell_scene(
    const std::filesystem::path& world_dir,
    std::string_view cell_id);

// Returns true iff `<world_dir>/layers/<cell_id>/` contains at least one `.stlayer` file.
[[nodiscard]] bool cell_has_collab_layers(
    const std::filesystem::path& world_dir,
    std::string_view cell_id) noexcept;

// JSON summary helpers for CLI & MCP responses (exact string/number types, no host absolute paths).
[[nodiscard]] scene::JsonValue collab_lease_to_json(const CollabLease& lease);
[[nodiscard]] scene::JsonValue lease_conflict_to_json(const LeaseConflictInfo& conflict);
[[nodiscard]] scene::JsonValue collab_field_conflict_to_json(const CollabFieldConflict& conflict);
[[nodiscard]] scene::JsonValue entity_provenance_to_json(const EntityProvenance& prov);

} // namespace stratum::world
