#pragma once

#include "stratum/core/math.hpp"
#include "stratum/network/protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::network {

struct InterestEntity {
    uint32_t net_id = 0;
    Float3 position{0.0f, 0.0f, 0.0f};
    float interest_radius = 100.0f;
    float base_priority = 1.0f;
    uint32_t ticks_since_sent = 0;
    bool dirty = true;
};

struct InterestClient {
    uint32_t client_id = 0;
    Float3 view_position{0.0f, 0.0f, 0.0f};
    float view_radius = 50.0f;
};

struct PrioritizedNetEntity {
    uint32_t net_id = 0;
    float priority = 0.0f;
    float distance = 0.0f;
};

class InterestManager {
public:
    explicit InterestManager(float cell_size = 32.0f) noexcept;
    ~InterestManager() = default;

    InterestManager(const InterestManager&) = delete;
    InterestManager& operator=(const InterestManager&) = delete;
    InterestManager(InterestManager&&) noexcept = default;
    InterestManager& operator=(InterestManager&&) noexcept = default;

    void set_cell_size(float cell_size) noexcept;
    [[nodiscard]] float cell_size() const noexcept { return cell_size_; }

    void rebuild(std::span<const InterestEntity> entities);
    void clear() noexcept;

    [[nodiscard]] static bool is_relevant(const InterestClient& client,
                                          const InterestEntity& entity) noexcept;

    [[nodiscard]] static float compute_priority(const InterestClient& client,
                                                const InterestEntity& entity,
                                                float dist) noexcept;

    void query_relevant(const InterestClient& client,
                        size_t mtu_bytes,
                        std::vector<uint32_t>& out_net_ids,
                        size_t bytes_per_entity = NetEntityState::kWireSize) const;

    void query_relevant_detailed(const InterestClient& client,
                                 size_t mtu_bytes,
                                 std::vector<PrioritizedNetEntity>& out_entities,
                                 size_t bytes_per_entity = NetEntityState::kWireSize) const;

    [[nodiscard]] size_t entity_count() const noexcept { return entities_.size(); }
    [[nodiscard]] size_t cell_count() const noexcept { return cells_.size(); }

private:
    struct CellCoord {
        int32_t x = 0;
        int32_t y = 0;
        int32_t z = 0;
        bool operator==(const CellCoord& other) const noexcept = default;
    };

    struct CellCoordHash {
        [[nodiscard]] size_t operator()(const CellCoord& c) const noexcept;
    };

    using CellMap = std::unordered_map<
        CellCoord,
        NetworkVector<uint32_t>,
        CellCoordHash,
        std::equal_to<CellCoord>,
        NetworkAllocator<std::pair<const CellCoord, NetworkVector<uint32_t>>>>;

    [[nodiscard]] CellCoord to_cell(Float3 p) const noexcept;

    float cell_size_ = 32.0f;
    float inv_cell_size_ = 1.0f / 32.0f;
    float max_grid_entity_radius_ = 0.0f;

    NetworkVector<InterestEntity> entities_;
    NetworkVector<uint32_t> global_indices_;
    CellMap cells_;
};

} // namespace stratum::network
