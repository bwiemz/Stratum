#include "stratum/assets/residency_manager.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace stratum::assets {

namespace {

float sanitize_priority(float priority) noexcept {
    if (!std::isfinite(priority) || priority < 0.0f) {
        return 0.0f;
    }
    return priority;
}

float sanitize_distance(float distance) noexcept {
    if (!std::isfinite(distance) || distance < 0.0f) {
        return 0.0f;
    }
    return distance;
}

} // namespace

AssetResidencyManager::AssetResidencyManager(AssetResidencyManager&& other) noexcept {
    std::lock_guard lock(other.mutex_);
    config_ = other.config_;
    records_ = std::move(other.records_);
    pending_any_pins_ = std::move(other.pending_any_pins_);
    pending_typed_pins_ = std::move(other.pending_typed_pins_);
    cpu_used_bytes_ = std::exchange(other.cpu_used_bytes_, 0ULL);
    cpu_peak_bytes_ = std::exchange(other.cpu_peak_bytes_, 0ULL);
    gpu_used_bytes_ = std::exchange(other.gpu_used_bytes_, 0ULL);
    gpu_peak_bytes_ = std::exchange(other.gpu_peak_bytes_, 0ULL);
    evictions_total_ = std::exchange(other.evictions_total_, 0ULL);
    reloads_total_ = std::exchange(other.reloads_total_, 0ULL);
    budget_overrun_frames_ = std::exchange(other.budget_overrun_frames_, 0ULL);
    last_overrun_frame_ = std::exchange(other.last_overrun_frame_, UINT64_MAX);
    thrash_warnings_ = std::exchange(other.thrash_warnings_, 0ULL);
    current_frame_ = std::exchange(other.current_frame_, 0ULL);
}

AssetResidencyManager& AssetResidencyManager::operator=(AssetResidencyManager&& other) noexcept {
    if (this != &other) {
        std::scoped_lock lock(mutex_, other.mutex_);
        config_ = other.config_;
        records_ = std::move(other.records_);
        pending_any_pins_ = std::move(other.pending_any_pins_);
        pending_typed_pins_ = std::move(other.pending_typed_pins_);
        cpu_used_bytes_ = std::exchange(other.cpu_used_bytes_, 0ULL);
        cpu_peak_bytes_ = std::exchange(other.cpu_peak_bytes_, 0ULL);
        gpu_used_bytes_ = std::exchange(other.gpu_used_bytes_, 0ULL);
        gpu_peak_bytes_ = std::exchange(other.gpu_peak_bytes_, 0ULL);
        evictions_total_ = std::exchange(other.evictions_total_, 0ULL);
        reloads_total_ = std::exchange(other.reloads_total_, 0ULL);
        budget_overrun_frames_ = std::exchange(other.budget_overrun_frames_, 0ULL);
        last_overrun_frame_ = std::exchange(other.last_overrun_frame_, UINT64_MAX);
        thrash_warnings_ = std::exchange(other.thrash_warnings_, 0ULL);
        current_frame_ = std::exchange(other.current_frame_, 0ULL);
    }
    return *this;
}

void AssetResidencyManager::set_budget(const ResidencyBudgetConfig& config) noexcept {
    std::lock_guard lock(mutex_);
    config_ = config;
}

ResidencyBudgetConfig AssetResidencyManager::budget() const noexcept {
    std::lock_guard lock(mutex_);
    return config_;
}

void AssetResidencyManager::set_current_frame(uint64_t frame) noexcept {
    std::lock_guard lock(mutex_);
    if (frame > current_frame_) {
        current_frame_ = frame;
    }
}

uint64_t AssetResidencyManager::current_frame() const noexcept {
    std::lock_guard lock(mutex_);
    return current_frame_;
}

void AssetResidencyManager::apply_pending_pins_locked(ResidencyRecord& rec) {
    const AssetKey key{rec.asset_id, rec.kind};
    if (auto tit = pending_typed_pins_.find(key); tit != pending_typed_pins_.end()) {
        rec.pin_count += tit->second;
        pending_typed_pins_.erase(tit);
    }
    if (auto ait = pending_any_pins_.find(rec.asset_id); ait != pending_any_pins_.end()) {
        rec.pin_count += ait->second;
        pending_any_pins_.erase(ait);
    }
}

void AssetResidencyManager::on_queued(uint64_t id,
                                      AssetKind kind,
                                      const AssetSourceDesc* source) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    const AssetKey key{id, kind};
    ResidencyRecord& rec = records_[key];
    rec.asset_id = id;
    rec.kind = kind;
    apply_pending_pins_locked(rec);
    if (source != nullptr) {
        rec.source = *source;
        rec.source.kind = kind;
    }
    if (rec.state != ResidencyState::Resident && rec.state != ResidencyState::Pinned) {
        rec.state = ResidencyState::Queued;
    }
}

void AssetResidencyManager::on_streaming(uint64_t id,
                                         AssetKind kind,
                                         const AssetSourceDesc* source) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    const AssetKey key{id, kind};
    ResidencyRecord& rec = records_[key];
    rec.asset_id = id;
    rec.kind = kind;
    apply_pending_pins_locked(rec);
    if (source != nullptr) {
        rec.source = *source;
        rec.source.kind = kind;
    }
    if (rec.state != ResidencyState::Resident && rec.state != ResidencyState::Pinned) {
        rec.state = ResidencyState::Streaming;
    }
}

void AssetResidencyManager::on_load_failed(uint64_t id, AssetKind kind) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    const AssetKey key{id, kind};
    auto it = records_.find(key);
    if (it == records_.end()) return;
    ResidencyRecord& rec = it->second;
    if (rec.state == ResidencyState::Queued || rec.state == ResidencyState::Streaming) {
        rec.state = ResidencyState::Unloaded;
        if (!rec.source.restreamable && rec.pin_count == 0u) {
            records_.erase(it);
        }
    }
}

void AssetResidencyManager::on_cancelled(uint64_t id, AssetKind kind) {
    on_load_failed(id, kind);
}

void AssetResidencyManager::on_resident(uint64_t id,
                                        AssetKind kind,
                                        uint64_t cpu_bytes,
                                        uint64_t gpu_bytes,
                                        const AssetSourceDesc* source) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    const AssetKey key{id, kind};
    auto [it, inserted] = records_.try_emplace(key);
    ResidencyRecord& rec = it->second;
    if (inserted) {
        rec.asset_id = id;
        rec.kind = kind;
    }
    apply_pending_pins_locked(rec);

    const bool was_resident =
        (rec.state == ResidencyState::Resident || rec.state == ResidencyState::Pinned);

    if (cpu_used_bytes_ >= rec.cpu_bytes) {
        cpu_used_bytes_ -= rec.cpu_bytes;
    } else {
        cpu_used_bytes_ = 0ULL;
    }
    if (gpu_used_bytes_ >= rec.gpu_bytes) {
        gpu_used_bytes_ -= rec.gpu_bytes;
    } else {
        gpu_used_bytes_ = 0ULL;
    }

    if (!was_resident && rec.ever_evicted) {
        ++rec.reload_count;
        ++reloads_total_;
        if (config_.thrash_window_frames > 0u &&
            current_frame_ >= rec.last_evicted_frame &&
            (current_frame_ - rec.last_evicted_frame) <= static_cast<uint64_t>(config_.thrash_window_frames)) {
            ++thrash_warnings_;
        }
    }

    rec.cpu_bytes = cpu_bytes;
    rec.gpu_bytes = gpu_bytes;
    cpu_used_bytes_ += cpu_bytes;
    gpu_used_bytes_ += gpu_bytes;
    cpu_peak_bytes_ = std::max(cpu_peak_bytes_, cpu_used_bytes_);
    gpu_peak_bytes_ = std::max(gpu_peak_bytes_, gpu_used_bytes_);
    rec.loaded_frame = current_frame_;
    if (current_frame_ > rec.last_used_frame) {
        rec.last_used_frame = current_frame_;
    }
    rec.state = (rec.pin_count > 0u) ? ResidencyState::Pinned : ResidencyState::Resident;

    if (source != nullptr && (!source->uri.empty() || source->restreamable)) {
        rec.source = *source;
        rec.source.kind = kind;
    }
}

void AssetResidencyManager::on_evicting(uint64_t id, AssetKind kind) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    auto it = records_.find(AssetKey{id, kind});
    if (it != records_.end()) {
        it->second.state = ResidencyState::Evicting;
    }
}

void AssetResidencyManager::on_evict_aborted(uint64_t id, AssetKind kind, bool still_resident) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    auto it = records_.find(AssetKey{id, kind});
    if (it == records_.end()) return;
    ResidencyRecord& rec = it->second;
    if (rec.state != ResidencyState::Evicting) {
        return;
    }
    if (still_resident) {
        rec.state = (rec.pin_count > 0u) ? ResidencyState::Pinned : ResidencyState::Resident;
    } else {
        if (cpu_used_bytes_ >= rec.cpu_bytes) {
            cpu_used_bytes_ -= rec.cpu_bytes;
        } else {
            cpu_used_bytes_ = 0ULL;
        }
        if (gpu_used_bytes_ >= rec.gpu_bytes) {
            gpu_used_bytes_ -= rec.gpu_bytes;
        } else {
            gpu_used_bytes_ = 0ULL;
        }
        rec.cpu_bytes = 0ULL;
        rec.gpu_bytes = 0ULL;
        rec.state = ResidencyState::Unloaded;
        if (!rec.source.restreamable && rec.pin_count == 0u) {
            records_.erase(it);
        }
    }
}

void AssetResidencyManager::on_evicted(uint64_t id, AssetKind kind, uint64_t frame) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    if (frame > current_frame_) {
        current_frame_ = frame;
    }
    auto it = records_.find(AssetKey{id, kind});
    if (it == records_.end()) return;
    ResidencyRecord& rec = it->second;

    if (cpu_used_bytes_ >= rec.cpu_bytes) {
        cpu_used_bytes_ -= rec.cpu_bytes;
    } else {
        cpu_used_bytes_ = 0ULL;
    }
    if (gpu_used_bytes_ >= rec.gpu_bytes) {
        gpu_used_bytes_ -= rec.gpu_bytes;
    } else {
        gpu_used_bytes_ = 0ULL;
    }

    rec.cpu_bytes = 0ULL;
    rec.gpu_bytes = 0ULL;
    rec.last_touched_frame = UINT64_MAX;
    rec.state = ResidencyState::Unloaded;
    rec.ever_evicted = true;
    rec.last_evicted_frame = current_frame_;
    ++rec.evict_count;
    ++evictions_total_;
    if (!rec.source.restreamable && rec.pin_count == 0u) {
        records_.erase(it);
    }
}

void AssetResidencyManager::on_unloaded(uint64_t id, AssetKind kind) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    auto it = records_.find(AssetKey{id, kind});
    if (it == records_.end()) return;
    ResidencyRecord& rec = it->second;

    if (cpu_used_bytes_ >= rec.cpu_bytes) {
        cpu_used_bytes_ -= rec.cpu_bytes;
    } else {
        cpu_used_bytes_ = 0ULL;
    }
    if (gpu_used_bytes_ >= rec.gpu_bytes) {
        gpu_used_bytes_ -= rec.gpu_bytes;
    } else {
        gpu_used_bytes_ = 0ULL;
    }

    rec.cpu_bytes = 0ULL;
    rec.gpu_bytes = 0ULL;
    rec.last_touched_frame = UINT64_MAX;
    rec.state = ResidencyState::Unloaded;
    if (!rec.source.restreamable && rec.pin_count == 0u) {
        records_.erase(it);
    }
}

void AssetResidencyManager::set_gpu_bytes(uint64_t id, AssetKind kind, uint64_t gpu_bytes) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    auto it = records_.find(AssetKey{id, kind});
    if (it == records_.end()) return;
    ResidencyRecord& rec = it->second;
    if (rec.state != ResidencyState::Resident && rec.state != ResidencyState::Pinned) {
        return;
    }
    if (gpu_used_bytes_ >= rec.gpu_bytes) {
        gpu_used_bytes_ -= rec.gpu_bytes;
    } else {
        gpu_used_bytes_ = 0ULL;
    }
    rec.gpu_bytes = gpu_bytes;
    gpu_used_bytes_ += gpu_bytes;
    gpu_peak_bytes_ = std::max(gpu_peak_bytes_, gpu_used_bytes_);
}

void AssetResidencyManager::pin(uint64_t id, std::optional<AssetKind> kind) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    if (kind.has_value()) {
        const AssetKey key{id, *kind};
        auto it = records_.find(key);
        if (it != records_.end()) {
            ++it->second.pin_count;
            if (it->second.state == ResidencyState::Resident) {
                it->second.state = ResidencyState::Pinned;
            }
        } else {
            ++pending_typed_pins_[key];
        }
        return;
    }

    bool matched = false;
    for (AssetKind k : {AssetKind::Mesh, AssetKind::Texture}) {
        auto it = records_.find(AssetKey{id, k});
        if (it != records_.end()) {
            ++it->second.pin_count;
            if (it->second.state == ResidencyState::Resident) {
                it->second.state = ResidencyState::Pinned;
            }
            matched = true;
        }
    }
    if (!matched) {
        ++pending_any_pins_[id];
    }
}

void AssetResidencyManager::unpin(uint64_t id, std::optional<AssetKind> kind) {
    if (id == 0ULL) return;
    std::lock_guard lock(mutex_);
    if (kind.has_value()) {
        const AssetKey key{id, *kind};
        auto it = records_.find(key);
        if (it != records_.end()) {
            if (it->second.pin_count > 0u) {
                --it->second.pin_count;
            }
            if (it->second.pin_count == 0u) {
                if (it->second.state == ResidencyState::Pinned) {
                    it->second.state = ResidencyState::Resident;
                } else if (it->second.state == ResidencyState::Unloaded &&
                           !it->second.source.restreamable) {
                    records_.erase(it);
                }
            }
        } else if (auto pit = pending_typed_pins_.find(key); pit != pending_typed_pins_.end()) {
            if (pit->second > 1u) {
                --pit->second;
            } else {
                pending_typed_pins_.erase(pit);
            }
        }
        return;
    }

    bool matched = false;
    for (AssetKind k : {AssetKind::Mesh, AssetKind::Texture}) {
        auto it = records_.find(AssetKey{id, k});
        if (it != records_.end()) {
            if (it->second.pin_count > 0u) {
                --it->second.pin_count;
            }
            if (it->second.pin_count == 0u) {
                if (it->second.state == ResidencyState::Pinned) {
                    it->second.state = ResidencyState::Resident;
                } else if (it->second.state == ResidencyState::Unloaded &&
                           !it->second.source.restreamable) {
                    records_.erase(it);
                }
            }
            matched = true;
        }
    }
    if (!matched) {
        if (auto pit = pending_any_pins_.find(id); pit != pending_any_pins_.end()) {
            if (pit->second > 1u) {
                --pit->second;
            } else {
                pending_any_pins_.erase(pit);
            }
        }
    }
}

bool AssetResidencyManager::is_pinned(uint64_t id, std::optional<AssetKind> kind) const noexcept {
    if (id == 0ULL) return false;
    std::lock_guard lock(mutex_);
    if (kind.has_value()) {
        const AssetKey key{id, *kind};
        if (auto it = records_.find(key); it != records_.end()) {
            return it->second.pin_count > 0u;
        }
        if (auto pit = pending_typed_pins_.find(key); pit != pending_typed_pins_.end() && pit->second > 0u) {
            return true;
        }
        auto ait = pending_any_pins_.find(id);
        return ait != pending_any_pins_.end() && ait->second > 0u;
    }

    for (AssetKind k : {AssetKind::Mesh, AssetKind::Texture}) {
        if (auto it = records_.find(AssetKey{id, k}); it != records_.end() && it->second.pin_count > 0u) {
            return true;
        }
        if (auto pit = pending_typed_pins_.find(AssetKey{id, k});
            pit != pending_typed_pins_.end() && pit->second > 0u) {
            return true;
        }
    }
    auto ait = pending_any_pins_.find(id);
    return ait != pending_any_pins_.end() && ait->second > 0u;
}

void AssetResidencyManager::touch(uint64_t id,
                                  uint64_t frame,
                                  float priority,
                                  float distance,
                                  bool visible,
                                  std::optional<AssetKind> kind) {
    if (id == 0ULL) return;
    const float clean_prio = sanitize_priority(priority);
    const float clean_dist = sanitize_distance(distance);

    std::lock_guard lock(mutex_);
    if (frame > current_frame_) {
        current_frame_ = frame;
    }

    auto apply_touch = [&](ResidencyRecord& rec) {
        if (frame > rec.last_used_frame) {
            rec.last_used_frame = frame;
        }
        if (rec.last_touched_frame == UINT64_MAX || frame > rec.last_touched_frame) {
            rec.last_touched_frame = frame;
            rec.priority = clean_prio;
            rec.distance = clean_dist;
            rec.visible = visible;
        } else if (frame == rec.last_touched_frame) {
            // Multiple references in the same frame: keep strongest protection
            rec.priority = std::max(rec.priority, clean_prio);
            rec.distance = std::min(rec.distance, clean_dist);
            rec.visible = rec.visible || visible;
        }
    };

    if (kind.has_value()) {
        if (auto it = records_.find(AssetKey{id, *kind}); it != records_.end()) {
            apply_touch(it->second);
        }
        return;
    }

    for (AssetKind k : {AssetKind::Mesh, AssetKind::Texture}) {
        if (auto it = records_.find(AssetKey{id, k}); it != records_.end()) {
            apply_touch(it->second);
        }
    }
}

void AssetResidencyManager::demote_on_unload(uint64_t id,
                                             uint64_t frame,
                                             float priority,
                                             float distance,
                                             std::optional<AssetKind> kind) {
    if (id == 0ULL) return;
    const float clean_prio = sanitize_priority(priority);
    const float clean_dist = sanitize_distance(distance);

    std::lock_guard lock(mutex_);
    if (frame > current_frame_) {
        current_frame_ = frame;
    }
    const uint64_t grace = static_cast<uint64_t>(config_.min_frames_before_evict);
    const uint64_t demoted_frame = (frame >= grace) ? (frame - grace) : 0ULL;

    auto apply_demote = [&](ResidencyRecord& rec) {
        // Do not demote an asset already touched as visible on this exact frame by another live cell.
        if (rec.last_touched_frame == frame && rec.visible) {
            return;
        }
        rec.visible = false;
        rec.priority = std::min(rec.priority, clean_prio);
        rec.distance = std::max(rec.distance, clean_dist);
        if (rec.last_used_frame > demoted_frame) {
            rec.last_used_frame = demoted_frame;
        }
        if (rec.last_touched_frame == frame) {
            rec.last_touched_frame = UINT64_MAX;
        }
    };

    if (kind.has_value()) {
        if (auto it = records_.find(AssetKey{id, *kind}); it != records_.end()) {
            apply_demote(it->second);
        }
        return;
    }
    for (AssetKind k : {AssetKind::Mesh, AssetKind::Texture}) {
        if (auto it = records_.find(AssetKey{id, k}); it != records_.end()) {
            apply_demote(it->second);
        }
    }
}

double AssetResidencyManager::compute_eviction_score(const ResidencyRecord& rec,
                                                     uint64_t current_frame) noexcept {
    const double prio = std::isfinite(rec.priority) ? std::max(0.0, static_cast<double>(rec.priority)) : 0.0;
    const double dist = (std::isfinite(rec.distance) && rec.distance >= 0.0f)
        ? static_cast<double>(rec.distance)
        : 1e6;
    const double dist_score = 1.0 / (1.0 + dist * 0.05);
    const double vis_bonus = rec.visible ? 1.5 : 1.0;
    const uint64_t age = (current_frame >= rec.last_used_frame)
        ? (current_frame - rec.last_used_frame)
        : 0ULL;
    const double recency_score = 1.0 / (1.0 + static_cast<double>(age) * 0.25);
    return prio * dist_score * vis_bonus * recency_score;
}

bool AssetResidencyManager::is_active_ref(uint64_t id,
                                          AssetKind kind,
                                          const ResidencyActiveRefs& refs) noexcept {
    if (refs.any_ids != nullptr && refs.any_ids->contains(id)) {
        return true;
    }
    if (kind == AssetKind::Mesh && refs.mesh_ids != nullptr && refs.mesh_ids->contains(id)) {
        return true;
    }
    if (kind == AssetKind::Texture && refs.texture_ids != nullptr && refs.texture_ids->contains(id)) {
        return true;
    }
    return false;
}

std::vector<ResidencyEvictionCandidate> AssetResidencyManager::plan_evictions(
    uint64_t frame,
    const ResidencyActiveRefs& active_refs,
    const std::function<uint32_t(uint64_t, AssetKind)>& ref_count_fn) const {
    struct RankedCandidate {
        ResidencyEvictionCandidate cand{};
        uint64_t last_used_frame = 0ULL;
        float distance = 0.0f;
        bool past_grace = false;
        bool picked = false;
    };

    std::lock_guard lock(mutex_);
    if (!config_.has_any_budget()) {
        return {};
    }

    const uint64_t eff_frame = std::max(frame, current_frame_);
    const uint64_t cpu_soft = config_.effective_cpu_soft();
    const uint64_t cpu_hard = config_.effective_cpu_hard();
    const uint64_t gpu_soft = config_.effective_gpu_soft();
    const uint64_t gpu_hard = config_.effective_gpu_hard();

    const bool over_cpu_soft = (cpu_soft > 0ULL && cpu_used_bytes_ > cpu_soft);
    const bool over_cpu_hard = (cpu_hard > 0ULL && cpu_used_bytes_ > cpu_hard);
    const bool over_gpu_soft = (gpu_soft > 0ULL && gpu_used_bytes_ > gpu_soft);
    const bool over_gpu_hard = (gpu_hard > 0ULL && gpu_used_bytes_ > gpu_hard);

    if (!over_cpu_soft && !over_cpu_hard && !over_gpu_soft && !over_gpu_hard) {
        return {};
    }

    std::vector<RankedCandidate> pool;
    pool.reserve(records_.size());

    for (const auto& [key, rec] : records_) {
        (void)key;
        if (rec.state != ResidencyState::Resident) {
            continue;
        }
        if (rec.pin_count > 0u) {
            continue;
        }
        if (is_active_ref(rec.asset_id, rec.kind, active_refs)) {
            continue;
        }
        if (ref_count_fn && ref_count_fn(rec.asset_id, rec.kind) > 0u) {
            continue;
        }
        const bool helps_cpu = (over_cpu_soft || over_cpu_hard) && rec.cpu_bytes > 0ULL;
        const bool helps_gpu = (over_gpu_soft || over_gpu_hard) && rec.gpu_bytes > 0ULL;
        if (!helps_cpu && !helps_gpu) {
            continue;
        }

        const uint64_t age = (eff_frame >= rec.last_used_frame)
            ? (eff_frame - rec.last_used_frame)
            : 0ULL;
        const bool past_grace = (age >= static_cast<uint64_t>(config_.min_frames_before_evict));

        RankedCandidate rc{};
        rc.cand.asset_id = rec.asset_id;
        rc.cand.kind = rec.kind;
        rc.cand.cpu_bytes = rec.cpu_bytes;
        rc.cand.gpu_bytes = rec.gpu_bytes;
        rc.cand.score = compute_eviction_score(rec, eff_frame);
        rc.last_used_frame = rec.last_used_frame;
        rc.distance = rec.distance;
        rc.past_grace = past_grace;
        pool.push_back(rc);
    }

    // Sort lowest-score (lowest priority / farthest / oldest / invisible) first, deterministic tie-breaks
    std::sort(pool.begin(), pool.end(), [](const RankedCandidate& a, const RankedCandidate& b) {
        if (std::abs(a.cand.score - b.cand.score) > 1e-12) {
            return a.cand.score < b.cand.score;
        }
        if (a.last_used_frame != b.last_used_frame) {
            return a.last_used_frame < b.last_used_frame;
        }
        if (std::abs(a.distance - b.distance) > 1e-4f) {
            return a.distance > b.distance;
        }
        if (a.cand.kind != b.cand.kind) {
            return static_cast<uint8_t>(a.cand.kind) < static_cast<uint8_t>(b.cand.kind);
        }
        return a.cand.asset_id < b.cand.asset_id;
    });

    std::vector<ResidencyEvictionCandidate> selected;
    uint64_t sim_cpu = cpu_used_bytes_;
    uint64_t sim_gpu = gpu_used_bytes_;

    auto still_over_hard = [&]() noexcept -> bool {
        return (cpu_hard > 0ULL && sim_cpu > cpu_hard) ||
               (gpu_hard > 0ULL && sim_gpu > gpu_hard);
    };
    auto still_over_soft = [&]() noexcept -> bool {
        return (cpu_soft > 0ULL && sim_cpu > cpu_soft) ||
               (gpu_soft > 0ULL && sim_gpu > gpu_soft);
    };

    // Pass 1: Aggressive hard-budget enforcement (ignores max_evictions_per_frame and grace window
    // so unpinned/unreferenced memory strictly stays <= hard_budget!)
    for (RankedCandidate& rc : pool) {
        if (!still_over_hard()) {
            break;
        }
        const bool need_cpu = (cpu_hard > 0ULL && sim_cpu > cpu_hard) && rc.cand.cpu_bytes > 0ULL;
        const bool need_gpu = (gpu_hard > 0ULL && sim_gpu > gpu_hard) && rc.cand.gpu_bytes > 0ULL;
        if (!need_cpu && !need_gpu) {
            continue;
        }
        rc.picked = true;
        sim_cpu = (sim_cpu >= rc.cand.cpu_bytes) ? (sim_cpu - rc.cand.cpu_bytes) : 0ULL;
        sim_gpu = (sim_gpu >= rc.cand.gpu_bytes) ? (sim_gpu - rc.cand.gpu_bytes) : 0ULL;
        selected.push_back(rc.cand);
    }

    // Pass 2: Gentle soft-budget enforcement (respects min_frames_before_evict and max_evictions_per_frame)
    uint32_t soft_evictions = 0u;
    for (RankedCandidate& rc : pool) {
        if (!still_over_soft()) {
            break;
        }
        if (rc.picked || !rc.past_grace) {
            continue;
        }
        if (config_.max_evictions_per_frame > 0u && soft_evictions >= config_.max_evictions_per_frame) {
            break;
        }
        const bool need_cpu = (cpu_soft > 0ULL && sim_cpu > cpu_soft) && rc.cand.cpu_bytes > 0ULL;
        const bool need_gpu = (gpu_soft > 0ULL && sim_gpu > gpu_soft) && rc.cand.gpu_bytes > 0ULL;
        if (!need_cpu && !need_gpu) {
            continue;
        }
        rc.picked = true;
        sim_cpu = (sim_cpu >= rc.cand.cpu_bytes) ? (sim_cpu - rc.cand.cpu_bytes) : 0ULL;
        sim_gpu = (sim_gpu >= rc.cand.gpu_bytes) ? (sim_gpu - rc.cand.gpu_bytes) : 0ULL;
        ++soft_evictions;
        selected.push_back(rc.cand);
    }

    return selected;
}

void AssetResidencyManager::finalize_enforce(uint64_t frame,
                                             bool* out_over_soft,
                                             bool* out_over_hard) {
    std::lock_guard lock(mutex_);
    if (frame > current_frame_) {
        current_frame_ = frame;
    }

    const uint64_t cpu_soft = config_.effective_cpu_soft();
    const uint64_t cpu_hard = config_.effective_cpu_hard();
    const uint64_t gpu_soft = config_.effective_gpu_soft();
    const uint64_t gpu_hard = config_.effective_gpu_hard();

    const bool over_soft = (cpu_soft > 0ULL && cpu_used_bytes_ > cpu_soft) ||
                           (gpu_soft > 0ULL && gpu_used_bytes_ > gpu_soft);
    const bool over_hard = (cpu_hard > 0ULL && cpu_used_bytes_ > cpu_hard) ||
                           (gpu_hard > 0ULL && gpu_used_bytes_ > gpu_hard);
    const uint64_t cpu_overrun_limit = (cpu_hard > 0ULL) ? cpu_hard : cpu_soft;
    const uint64_t gpu_overrun_limit = (gpu_hard > 0ULL) ? gpu_hard : gpu_soft;
    const bool is_overrun = (cpu_overrun_limit > 0ULL && cpu_used_bytes_ > cpu_overrun_limit) ||
                            (gpu_overrun_limit > 0ULL && gpu_used_bytes_ > gpu_overrun_limit);

    if (is_overrun && last_overrun_frame_ != current_frame_) {
        ++budget_overrun_frames_;
        last_overrun_frame_ = current_frame_;
    }

    if (out_over_soft != nullptr) {
        *out_over_soft = over_soft;
    }
    if (out_over_hard != nullptr) {
        *out_over_hard = over_hard;
    }
}

bool AssetResidencyManager::can_dispatch_async_load() const noexcept {
    std::lock_guard lock(mutex_);
    if (config_.max_async_loads_in_flight == 0u) {
        return true;
    }
    uint32_t in_flight = 0u;
    for (const auto& [key, rec] : records_) {
        (void)key;
        if (rec.state == ResidencyState::Streaming) {
            ++in_flight;
        }
    }
    return in_flight < config_.max_async_loads_in_flight;
}

std::optional<ResidencyRecord> AssetResidencyManager::record(uint64_t id, AssetKind kind) const {
    std::lock_guard lock(mutex_);
    auto it = records_.find(AssetKey{id, kind});
    if (it == records_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<AssetSourceDesc> AssetResidencyManager::source_desc(uint64_t id, AssetKind kind) const {
    std::lock_guard lock(mutex_);
    auto it = records_.find(AssetKey{id, kind});
    if (it == records_.end() || (!it->second.source.restreamable && it->second.source.uri.empty())) {
        return std::nullopt;
    }
    return it->second.source;
}

std::vector<ResidencyRecord> AssetResidencyManager::all_records() const {
    std::lock_guard lock(mutex_);
    std::vector<ResidencyRecord> out;
    out.reserve(records_.size());
    for (const auto& [key, rec] : records_) {
        (void)key;
        out.push_back(rec);
    }
    std::sort(out.begin(), out.end(), [](const ResidencyRecord& a, const ResidencyRecord& b) {
        if (a.kind != b.kind) {
            return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
        }
        return a.asset_id < b.asset_id;
    });
    return out;
}

ResidencyStats AssetResidencyManager::stats() const noexcept {
    std::lock_guard lock(mutex_);
    ResidencyStats s{};
    s.tracked_count = static_cast<uint32_t>(records_.size());
    for (const auto& [key, rec] : records_) {
        (void)key;
        switch (rec.state) {
            case ResidencyState::Unloaded:  ++s.unloaded_count; break;
            case ResidencyState::Queued:    ++s.queued_count; break;
            case ResidencyState::Streaming: ++s.streaming_count; break;
            case ResidencyState::Resident:  ++s.resident_count; break;
            case ResidencyState::Pinned:
                ++s.resident_count;
                ++s.pinned_count;
                break;
            case ResidencyState::Evicting:  ++s.evicting_count; break;
        }
    }
    s.cpu_used_bytes = cpu_used_bytes_;
    s.cpu_peak_bytes = cpu_peak_bytes_;
    s.cpu_soft_budget_bytes = config_.cpu_soft_budget_bytes;
    s.cpu_hard_budget_bytes = config_.cpu_hard_budget_bytes;
    s.gpu_used_bytes = gpu_used_bytes_;
    s.gpu_peak_bytes = gpu_peak_bytes_;
    s.gpu_soft_budget_bytes = config_.gpu_soft_budget_bytes;
    s.gpu_hard_budget_bytes = config_.gpu_hard_budget_bytes;
    s.evictions_total = evictions_total_;
    s.reloads_total = reloads_total_;
    s.budget_overrun_frames = budget_overrun_frames_;
    s.thrash_warnings = thrash_warnings_;
    s.current_frame = current_frame_;
    return s;
}

core::ResidencyMemoryDebugInfo AssetResidencyManager::debug_memory_info(size_t max_top_assets) const {
    core::ResidencyMemoryDebugInfo out{};
    std::vector<ResidencyRecord> recs;
    {
        std::lock_guard lock(mutex_);
        out.tracked_count = static_cast<uint32_t>(records_.size());
        recs.reserve(records_.size());
        for (const auto& [key, rec] : records_) {
            (void)key;
            switch (rec.state) {
                case ResidencyState::Queued:    ++out.queued_count; break;
                case ResidencyState::Streaming: ++out.streaming_count; break;
                case ResidencyState::Resident:  ++out.resident_count; break;
                case ResidencyState::Pinned:
                    ++out.resident_count;
                    ++out.pinned_count;
                    break;
                case ResidencyState::Unloaded:
                case ResidencyState::Evicting:
                    break;
            }
            if (rec.cpu_bytes > 0ULL || rec.gpu_bytes > 0ULL ||
                rec.state == ResidencyState::Resident || rec.state == ResidencyState::Pinned) {
                recs.push_back(rec);
            }
        }
        out.cpu_used_bytes = cpu_used_bytes_;
        out.cpu_peak_bytes = cpu_peak_bytes_;
        out.cpu_soft_budget_bytes = config_.cpu_soft_budget_bytes;
        out.cpu_hard_budget_bytes = config_.cpu_hard_budget_bytes;
        out.gpu_used_bytes = gpu_used_bytes_;
        out.gpu_peak_bytes = gpu_peak_bytes_;
        out.gpu_soft_budget_bytes = config_.gpu_soft_budget_bytes;
        out.gpu_hard_budget_bytes = config_.gpu_hard_budget_bytes;
        out.evictions_total = evictions_total_;
        out.reloads_total = reloads_total_;
        out.thrash_warnings = thrash_warnings_;
    }

    std::sort(recs.begin(), recs.end(), [](const ResidencyRecord& a, const ResidencyRecord& b) {
        const uint64_t ta = a.cpu_bytes + a.gpu_bytes;
        const uint64_t tb = b.cpu_bytes + b.gpu_bytes;
        if (ta != tb) return ta > tb;
        if (a.kind != b.kind) return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
        return a.asset_id < b.asset_id;
    });

    const size_t n = std::min(max_top_assets, recs.size());
    out.top_assets.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        const ResidencyRecord& r = recs[i];
        out.top_assets.push_back(core::ResidentAssetDebugEntry{
            r.asset_id,
            std::string(to_string(r.kind)),
            std::string(to_string(r.state)),
            r.source.uri,
            r.cpu_bytes,
            r.gpu_bytes,
            r.pin_count,
            r.visible,
            r.priority
        });
    }
    return out;
}

void AssetResidencyManager::clear() noexcept {
    std::lock_guard lock(mutex_);
    records_.clear();
    pending_any_pins_.clear();
    pending_typed_pins_.clear();
    cpu_used_bytes_ = 0ULL;
    cpu_peak_bytes_ = 0ULL;
    gpu_used_bytes_ = 0ULL;
    gpu_peak_bytes_ = 0ULL;
    evictions_total_ = 0ULL;
    reloads_total_ = 0ULL;
    budget_overrun_frames_ = 0ULL;
    last_overrun_frame_ = UINT64_MAX;
    thrash_warnings_ = 0ULL;
    current_frame_ = 0ULL;
}

} // namespace stratum::assets
