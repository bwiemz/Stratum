#pragma once

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/meshlet.hpp"
#include "stratum/assets/residency_manager.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/job_system.hpp"

#include <climits>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::assets {

struct AsyncLoadHandle {
    uint64_t request_id = 0;
    bool is_texture = false;

    [[nodiscard]] constexpr bool is_valid() const noexcept { return request_id != 0; }
    constexpr bool operator==(const AsyncLoadHandle&) const = default;
};

enum class AsyncLoadState : uint8_t {
    NotFound = 0,
    Pending = 1,
    Ready = 2,
    Failed = 3,
    Cancelled = 4,
};

struct AsyncLoadStats {
    uint64_t total_dispatched = 0ULL;
    uint64_t total_completed = 0ULL;
    uint64_t total_failed = 0ULL;
    uint64_t total_cancelled = 0ULL;
    uint64_t total_dedup_hits = 0ULL;
    uint32_t in_flight_workers = 0u;
    uint32_t queued_dispatches = 0u;
    uint32_t ready_to_commit = 0u;
    uint32_t retained_records = 0u;
};

struct EvictionReport {
    uint32_t evicted_meshes = 0;
    uint32_t evicted_textures = 0;
    uint64_t freed_bytes = 0;
};

class AssetRegistry {
public:
    AssetRegistry();
    ~AssetRegistry();

    AssetRegistry(const AssetRegistry&) = delete;
    AssetRegistry& operator=(const AssetRegistry&) = delete;
    AssetRegistry(AssetRegistry&& other) noexcept;
    AssetRegistry& operator=(AssetRegistry&& other) noexcept;

    [[nodiscard]] static uint64_t compute_asset_id(std::string_view uri) noexcept;

    // Optional persistent AssetDatabase binding for resolving `asset://<uuid>` URIs
    void set_asset_database(const AssetDatabase* db) noexcept { asset_db_ = db; }
    [[nodiscard]] const AssetDatabase* asset_database() const noexcept { return asset_db_; }

    // Synchronous mesh loading (`proc://...`, `asset://<uuid>`, `file://...`, or `.obj`/`.gltf`/`.glb`/`.stmesh`)
    [[nodiscard]] Result<uint64_t> load_mesh(std::string_view uri,
                                             const std::filesystem::path& base_dir = {});
    [[nodiscard]] Result<uint64_t> reload_mesh(std::string_view uri,
                                               const std::filesystem::path& base_dir = {});
    uint64_t register_mesh(std::string_view uri, MeshData mesh);

    [[nodiscard]] const MeshData* get_mesh(uint64_t id) const noexcept;
    [[nodiscard]] const std::string* get_uri(uint64_t id) const noexcept;
    [[nodiscard]] std::optional<uint64_t> find_id(
        std::string_view uri,
        const std::filesystem::path& base_dir = {}) const noexcept;
    [[nodiscard]] std::vector<uint64_t> all_mesh_ids() const;

    [[nodiscard]] size_t mesh_count() const noexcept;
    [[nodiscard]] uint64_t registry_id() const noexcept;
    [[nodiscard]] uint64_t mesh_revision() const noexcept;
    [[nodiscard]] uint64_t tracked_bytes() const noexcept;
    [[nodiscard]] std::unordered_set<std::string> resident_mesh_uris() const;

    bool unload_mesh(uint64_t id) noexcept;
    void retain_mesh(uint64_t id) noexcept;
    void release_mesh(uint64_t id) noexcept;
    [[nodiscard]] uint32_t mesh_ref_count(uint64_t id) const noexcept;

    // Synchronous texture loading (`tex://...`, `asset://<uuid>`, `file://...`, or `.sttex`/`.png`/`.tga`/`.ppm`)
    [[nodiscard]] Result<uint64_t> load_texture(std::string_view uri,
                                                const std::filesystem::path& base_dir = {},
                                                bool srgb = true);
    [[nodiscard]] Result<uint64_t> reload_texture(std::string_view uri,
                                                  const std::filesystem::path& base_dir = {},
                                                  bool srgb = true);
    uint64_t register_texture(std::string_view uri, TextureData texture);

    [[nodiscard]] const TextureData* get_texture(uint64_t id) const noexcept;
    [[nodiscard]] const std::string* get_texture_uri(uint64_t id) const noexcept;
    [[nodiscard]] std::optional<uint64_t> find_texture_id(
        std::string_view uri,
        const std::filesystem::path& base_dir = {},
        bool srgb = true) const noexcept;
    [[nodiscard]] std::vector<uint64_t> all_texture_ids() const;
    [[nodiscard]] size_t texture_count() const noexcept;
    [[nodiscard]] uint64_t texture_revision() const noexcept;
    [[nodiscard]] std::unordered_set<std::string> resident_texture_keys() const;

    bool unload_texture(uint64_t id) noexcept;
    void retain_texture(uint64_t id) noexcept;
    void release_texture(uint64_t id) noexcept;
    [[nodiscard]] uint32_t texture_ref_count(uint64_t id) const noexcept;

    // Asynchronous JobSystem-backed loading (disk I/O + CPU decode on worker threads;
    // main-thread commit via pump_async_loads() / wait_async_loads()).
    // Safe for concurrent calls across multiple threads (subscriber ref-counted URI dedup).
    [[nodiscard]] AsyncLoadHandle load_mesh_async(core::JobSystem& jobs,
                                                  std::string_view uri,
                                                  const std::filesystem::path& base_dir = {});
    [[nodiscard]] AsyncLoadHandle load_texture_async(core::JobSystem& jobs,
                                                     std::string_view uri,
                                                     const std::filesystem::path& base_dir = {},
                                                     bool srgb = true);
    // Cancels a pending async request handle. If other live handles share the same
    // deduplicated in-flight asset URI, only this handle is cancelled; once the final
    // subscriber cancels, the underlying worker job is cancelled immediately.
    bool cancel_async_load(AsyncLoadHandle handle) noexcept;
    uint32_t pump_async_loads(uint32_t max_commits = UINT32_MAX,
                              core::JobSystem* fallback_jobs = nullptr);
    void wait_async_loads(core::JobSystem& jobs);
    [[nodiscard]] AsyncLoadState async_state(AsyncLoadHandle handle) const noexcept;
    [[nodiscard]] Result<uint64_t> async_result(AsyncLoadHandle handle) const;
    [[nodiscard]] size_t pending_async_count() const noexcept;
    [[nodiscard]] AsyncLoadStats async_stats() const noexcept;

    // Evicts all unreferenced, unpinned meshes & textures not present in `keep_*_ids` and with ref_count == 0.
    EvictionReport evict_unused(const std::unordered_set<uint64_t>& keep_mesh_ids,
                                const std::unordered_set<uint64_t>& keep_texture_ids) noexcept;

    // Rank 13 Asset Residency Management & Streaming Budgets
    void set_residency_budget(const ResidencyBudgetConfig& config) noexcept;
    [[nodiscard]] ResidencyBudgetConfig residency_budget() const noexcept;
    void set_residency_frame(uint64_t frame) noexcept;
    void pin_asset(uint64_t id, std::optional<AssetKind> kind = std::nullopt);
    void unpin_asset(uint64_t id, std::optional<AssetKind> kind = std::nullopt);
    [[nodiscard]] bool is_asset_pinned(uint64_t id, std::optional<AssetKind> kind = std::nullopt) const noexcept;
    void touch_asset(uint64_t id,
                     uint64_t frame,
                     float priority = 1.0f,
                     float distance = 0.0f,
                     bool visible = true,
                     std::optional<AssetKind> kind = std::nullopt);
    void demote_asset_on_unload(uint64_t id,
                                uint64_t frame,
                                float priority = 0.1f,
                                float distance = 1e4f,
                                std::optional<AssetKind> kind = std::nullopt);
    void set_asset_gpu_bytes(uint64_t id, AssetKind kind, uint64_t gpu_bytes);

    [[nodiscard]] ResidencyEnforceResult enforce_residency_budget(
        uint64_t frame,
        const std::unordered_set<uint64_t>& active_mesh_refs,
        const std::unordered_set<uint64_t>& active_texture_refs,
        const ResidencyEvictCallback& on_evict_cb = {});

    [[nodiscard]] ResidencyEnforceResult enforce_residency_budget(
        uint64_t frame,
        const std::unordered_set<uint64_t>& active_refs,
        const ResidencyEvictCallback& on_evict_cb = {});

    // Seamlessly re-streams an evicted mesh/texture using its preserved AssetSourceDesc.
    [[nodiscard]] Result<uint64_t> ensure_mesh_resident(uint64_t id);
    [[nodiscard]] Result<uint64_t> ensure_texture_resident(uint64_t id);

    [[nodiscard]] ResidencyStats residency_stats() const noexcept;
    [[nodiscard]] std::optional<ResidencyRecord> residency_record(uint64_t id, AssetKind kind) const;
    [[nodiscard]] const AssetResidencyManager& residency_manager() const noexcept { return *residency_; }
    [[nodiscard]] AssetResidencyManager& residency_manager() noexcept { return *residency_; }

    void clear() noexcept;

private:
    struct AssetEntry {
        std::string uri;
        MeshData mesh;
        uint64_t tracked_bytes = 0;
        uint32_t ref_count = 0;
    };

    struct TextureEntry {
        std::string uri;
        std::string cache_key;
        TextureData texture;
        uint64_t tracked_bytes = 0;
        uint32_t ref_count = 0;
    };

    struct AsyncState;

    uint64_t register_mesh_internal(std::string_view uri, MeshData mesh, const AssetSourceDesc* source);
    uint64_t register_texture_internal(std::string_view uri, TextureData texture, const AssetSourceDesc* source);
    void dispatch_queued_async_loads(core::JobSystem* fallback_jobs = nullptr);
    void drain_async_state() noexcept;

    static uint64_t next_registry_id() noexcept;

    mutable std::mutex registry_mutex_;
    uint64_t registry_id_ = 0u;
    const AssetDatabase* asset_db_ = nullptr;
    std::unordered_map<uint64_t, AssetEntry> entries_;
    std::unordered_map<std::string, uint64_t> uri_to_id_;
    std::unordered_map<uint64_t, TextureEntry> tex_entries_;
    std::unordered_map<std::string, uint64_t> tex_uri_to_id_;
    uint64_t total_tracked_bytes_ = 0;
    uint64_t mesh_revision_ = 1u;
    uint64_t texture_revision_ = 1u;

    std::shared_ptr<AssetResidencyManager> residency_;
    std::shared_ptr<AsyncState> async_;
};

} // namespace stratum::assets
