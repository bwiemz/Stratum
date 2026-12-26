#include "stratum/network/interest.hpp"

#include "stratum/core/hash.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::network {

size_t InterestManager::CellCoordHash::operator()(const CellCoord& c) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(c.x)));
    h = hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(c.y)));
    h = hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(c.z)));
    return static_cast<size_t>(h);
}

InterestManager::InterestManager(float cell_size) noexcept {
    set_cell_size(cell_size);
}

void InterestManager::set_cell_size(float cell_size) noexcept {
    cell_size_ = std::max(cell_size, 1.0f);
    inv_cell_size_ = 1.0f / cell_size_;
}

InterestManager::CellCoord InterestManager::to_cell(Float3 p) const noexcept {
    return CellCoord{
        static_cast<int32_t>(std::floor(p.x * inv_cell_size_)),
        static_cast<int32_t>(std::floor(p.y * inv_cell_size_)),
        static_cast<int32_t>(std::floor(p.z * inv_cell_size_))
    };
}

void InterestManager::clear() noexcept {
    entities_.clear();
    entities_.shrink_to_fit();
    global_indices_.clear();
    global_indices_.shrink_to_fit();
    cells_.clear();
    max_grid_entity_radius_ = 0.0f;
}

void InterestManager::rebuild(std::span<const InterestEntity> entities) {
    entities_.assign(entities.begin(), entities.end());
    global_indices_.clear();
    for (auto& kv : cells_) {
        kv.second.clear();
    }
    max_grid_entity_radius_ = 0.0f;

    const float large_threshold = cell_size_ * 8.0f;
    for (uint32_t i = 0; i < static_cast<uint32_t>(entities_.size()); ++i) {
        const InterestEntity& e = entities_[i];
        const float r = std::max(0.0f, e.interest_radius);
        if (r > large_threshold) {
            global_indices_.push_back(i);
        } else {
            max_grid_entity_radius_ = std::max(max_grid_entity_radius_, r);
            const CellCoord c = to_cell(e.position);
            cells_[c].push_back(i);
        }
    }
}

bool InterestManager::is_relevant(const InterestClient& client,
                                  const InterestEntity& entity) noexcept {
    const float max_dist = std::max(0.0f, entity.interest_radius) + std::max(0.0f, client.view_radius);
    const float dx = entity.position.x - client.view_position.x;
    const float dy = entity.position.y - client.view_position.y;
    const float dz = entity.position.z - client.view_position.z;
    const float dist_sq = dx * dx + dy * dy + dz * dz;
    return dist_sq <= (max_dist * max_dist);
}

float InterestManager::compute_priority(const InterestClient& client,
                                        const InterestEntity& entity,
                                        float dist) noexcept {
    (void)client;
    const float base = std::max(0.01f, entity.base_priority);
    const float staleness = 1.0f + static_cast<float>(entity.ticks_since_sent) * 0.25f;
    const float dirty_boost = entity.dirty ? 2.0f : 1.0f;
    return (base * staleness * dirty_boost) / std::max(dist, 0.5f);
}

void InterestManager::query_relevant(const InterestClient& client,
                                     size_t mtu_bytes,
                                     std::vector<uint32_t>& out_net_ids,
                                     size_t bytes_per_entity) const {
    out_net_ids.clear();
    std::vector<PrioritizedNetEntity> detailed;
    query_relevant_detailed(client, mtu_bytes, detailed, bytes_per_entity);
    out_net_ids.reserve(detailed.size());
    for (const PrioritizedNetEntity& item : detailed) {
        out_net_ids.push_back(item.net_id);
    }
}

void InterestManager::query_relevant_detailed(const InterestClient& client,
                                              size_t mtu_bytes,
                                              std::vector<PrioritizedNetEntity>& out_entities,
                                              size_t bytes_per_entity) const {
    out_entities.clear();
    if (bytes_per_entity == 0 || mtu_bytes < bytes_per_entity || entities_.empty()) {
        return;
    }

    const size_t max_count = std::min(mtu_bytes, kMaxPacketPayload) / bytes_per_entity;
    if (max_count == 0) {
        return;
    }

    NetworkVector<PrioritizedNetEntity> candidates;

    auto consider = [&](uint32_t idx) {
        const InterestEntity& e = entities_[idx];
        const float max_dist = std::max(0.0f, e.interest_radius) + std::max(0.0f, client.view_radius);
        const float dx = e.position.x - client.view_position.x;
        const float dy = e.position.y - client.view_position.y;
        const float dz = e.position.z - client.view_position.z;
        const float dist_sq = dx * dx + dy * dy + dz * dz;
        if (dist_sq <= max_dist * max_dist) {
            const float dist = std::sqrt(dist_sq);
            candidates.push_back(PrioritizedNetEntity{
                e.net_id,
                compute_priority(client, e, dist),
                dist
            });
        }
    };

    const float search_r = std::max(0.0f, client.view_radius) + max_grid_entity_radius_;
    const CellCoord cmin = to_cell(Float3{
        client.view_position.x - search_r,
        client.view_position.y - search_r,
        client.view_position.z - search_r
    });
    const CellCoord cmax = to_cell(Float3{
        client.view_position.x + search_r,
        client.view_position.y + search_r,
        client.view_position.z + search_r
    });

    const int64_t nx = static_cast<int64_t>(cmax.x) - static_cast<int64_t>(cmin.x) + 1;
    const int64_t ny = static_cast<int64_t>(cmax.y) - static_cast<int64_t>(cmin.y) + 1;
    const int64_t nz = static_cast<int64_t>(cmax.z) - static_cast<int64_t>(cmin.z) + 1;
    const uint64_t cell_span = (nx > 0 && ny > 0 && nz > 0)
                                   ? (static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny) * static_cast<uint64_t>(nz))
                                   : UINT64_MAX;

    if (cell_span <= entities_.size() && !cells_.empty()) {
        for (uint32_t idx : global_indices_) {
            consider(idx);
        }
        for (int32_t cx = cmin.x; cx <= cmax.x; ++cx) {
            for (int32_t cy = cmin.y; cy <= cmax.y; ++cy) {
                for (int32_t cz = cmin.z; cz <= cmax.z; ++cz) {
                    auto it = cells_.find(CellCoord{cx, cy, cz});
                    if (it == cells_.end()) {
                        continue;
                    }
                    for (uint32_t idx : it->second) {
                        consider(idx);
                    }
                }
            }
        }
    } else {
        candidates.reserve(entities_.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(entities_.size()); ++i) {
            consider(i);
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const PrioritizedNetEntity& a, const PrioritizedNetEntity& b) {
                  if (a.priority != b.priority) {
                      return a.priority > b.priority;
                  }
                  return a.net_id < b.net_id;
              });

    const size_t emit = std::min(max_count, candidates.size());
    out_entities.assign(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(emit));
}

} // namespace stratum::network
