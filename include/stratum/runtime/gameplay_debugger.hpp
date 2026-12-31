#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stratum::runtime {

// ============================================================================
// P2 Rank 19: Integrated AI-Assisted Gameplay Diagnostic Engine (Pure-CPU)
// ============================================================================

inline constexpr uint32_t kGameplayTraceSchemaVersion = 1u;
inline constexpr uint32_t kDefaultEventRingCapacity = 4096u;
inline constexpr uint32_t kMaxEventRingCapacity = 65536u;
inline constexpr uint32_t kDefaultCheckpointCapacity = 2048u;
inline constexpr uint32_t kMaxCheckpointCapacity = 32768u;
inline constexpr uint32_t kDefaultMaxEntitiesPerCheckpoint = 64u;
inline constexpr uint32_t kMaxEntitiesPerCheckpoint = 256u;
inline constexpr size_t kMaxTraceJsonBytes = 32u * 1024u * 1024u;
inline constexpr uint32_t kMaxTraceJsonDepth = 32u;
inline constexpr size_t kMaxEventStringBytes = 512u;
inline constexpr float kMaxSafeTraceFloat = 1.0e7f;
inline constexpr double kMaxSafeWorldCoordM = 1.0e9;

enum class GameplayEventCategory : uint8_t {
    Input = 0,
    PhysicsContact = 1,
    Trigger = 2,
    CombatHit = 3,
    AiTransition = 4,
    AnimState = 5,
    MotionWarp = 6,
    Destruction = 7,
    NetworkSnapshot = 8,
    SaveLoad = 9,
    AssertionFailure = 10,
    Custom = 11,
};

inline constexpr size_t kGameplayEventCategoryCount = 12u;

[[nodiscard]] std::string_view gameplay_event_category_to_string(GameplayEventCategory cat) noexcept;
[[nodiscard]] std::optional<GameplayEventCategory> parse_gameplay_event_category(std::string_view text) noexcept;

struct GameplayEvent {
    uint64_t seq = 0ULL;
    uint64_t fixed_tick = 0ULL;
    GameplayEventCategory category = GameplayEventCategory::Custom;
    uint64_t entity_id = 0ULL;
    std::string entity_name;
    std::string peer_entity_name;
    WorldCoord3 world_pos{};
    float value_f32 = 0.0f;
    std::string state_tag;
    std::string detail;

    [[nodiscard]] bool operator==(const GameplayEvent&) const = default;
};

// Bounded causal event ring buffer with lazy allocation (zero bytes allocated until first push).
class GameplayEventRing {
public:
    GameplayEventRing() = default;
    explicit GameplayEventRing(uint32_t cap);

    [[nodiscard]] Status configure(uint32_t cap);
    uint64_t push(GameplayEvent ev);
    void clear() noexcept;
    void reset() noexcept;

    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] uint32_t size() const noexcept { return count_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0u; }
    [[nodiscard]] uint64_t total_recorded() const noexcept { return total_recorded_; }
    [[nodiscard]] uint64_t evicted_count() const noexcept { return evicted_count_; }
    [[nodiscard]] uint64_t next_seq() const noexcept { return next_seq_; }

    [[nodiscard]] std::vector<GameplayEvent> ordered_events() const;
    [[nodiscard]] const GameplayEvent* find_by_seq(uint64_t seq) const noexcept;

private:
    std::vector<GameplayEvent> buffer_;
    uint32_t capacity_ = kDefaultEventRingCapacity;
    uint32_t head_ = 0u;
    uint32_t count_ = 0u;
    uint64_t next_seq_ = 1ULL;
    uint64_t total_recorded_ = 0ULL;
    uint64_t evicted_count_ = 0ULL;
};

struct EntityCheckpointSample {
    uint64_t entity_id = 0ULL;
    std::string entity_name;
    WorldCoord3 world_pos{};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    std::string state_tag;

    [[nodiscard]] bool operator==(const EntityCheckpointSample&) const = default;
};

struct TickCheckpoint {
    uint64_t tick = 0ULL;
    double sim_time = 0.0;
    uint64_t state_hash = 0ULL;
    std::vector<EntityCheckpointSample> entities;

    [[nodiscard]] bool operator==(const TickCheckpoint&) const = default;
};

struct GameplayDebuggerConfig {
    bool enabled = false; // Zero-overhead default: single predicted branch check when disabled!
    uint32_t event_ring_capacity = kDefaultEventRingCapacity;
    uint32_t checkpoint_capacity = kDefaultCheckpointCapacity;
    uint32_t checkpoint_interval = 1u;
    uint32_t max_entities_per_checkpoint = kDefaultMaxEntitiesPerCheckpoint;
    bool capture_inputs = true;
    bool capture_physics = true;
    bool capture_ai = true;
    bool capture_anim = true;
    bool capture_motion_warp = true;
    bool capture_destruction = true;
    bool capture_save_load = true;
};

struct GameplayTraceMetadata {
    uint32_t schema_version = kGameplayTraceSchemaVersion;
    std::string session_name;
    std::string scene_name;
    uint64_t scene_hash = 0ULL;
    uint64_t rng_seed = 0ULL;
    double fixed_dt = SimulationClock::kDefaultFixedDt;
    uint64_t total_ticks = 0ULL;
    uint64_t final_state_hash = 0ULL;
    uint64_t total_events_recorded = 0ULL;
    uint64_t evicted_events = 0ULL;
    uint64_t evicted_checkpoints = 0ULL;
    bool completed = false;
    std::string outcome_tag;

    [[nodiscard]] bool operator==(const GameplayTraceMetadata&) const = default;
};

struct GameplayTrace {
    GameplayTraceMetadata meta{};
    std::vector<TickCheckpoint> checkpoints;
    std::vector<GameplayEvent> events;

    [[nodiscard]] bool operator==(const GameplayTrace&) const = default;
};

// Live opt-in gameplay diagnostic recorder owned by SimulationSession.
// When `enabled_ == false`, consumes zero dynamic allocations and costs a single branch check.
class GameplayDebugger {
public:
    GameplayDebugger() = default;

    [[nodiscard]] Status configure(const GameplayDebuggerConfig& cfg);
    void set_enabled(bool enable) noexcept {
        enabled_ = enable;
        config_.enabled = enable;
    }
    [[nodiscard]] bool is_enabled() const noexcept { return enabled_; }
    [[nodiscard]] const GameplayDebuggerConfig& config() const noexcept { return config_; }

    // Clears recorded events/checkpoints and trackers while keeping enabled flag & config.
    void reset() noexcept;
    // Disables and releases all backing buffers cleanly.
    void clear() noexcept;

    void set_session_info(std::string session_name,
                          std::string scene_name,
                          uint64_t scene_hash,
                          uint64_t rng_seed,
                          double fixed_dt);
    void set_outcome(bool completed, std::string outcome_tag);

    uint64_t record_event(GameplayEvent ev);
    void record_checkpoint(TickCheckpoint cp);

    [[nodiscard]] GameplayTrace export_trace(uint64_t current_tick,
                                             uint64_t final_state_hash) const;

    [[nodiscard]] const GameplayEventRing& event_ring() const noexcept { return event_ring_; }
    [[nodiscard]] std::vector<TickCheckpoint> ordered_checkpoints() const;
    [[nodiscard]] uint32_t checkpoint_count() const noexcept { return cp_count_; }
    [[nodiscard]] uint64_t evicted_checkpoints() const noexcept { return cp_evicted_; }

    // Internal transition trackers (populated ONLY when enabled_ == true)
    [[nodiscard]] uint32_t prev_action_bits() const noexcept { return prev_action_bits_; }
    void set_prev_action_bits(uint32_t bits) noexcept { prev_action_bits_ = bits; }
    [[nodiscard]] bool has_prev_action_bits() const noexcept { return has_prev_action_bits_; }
    void set_has_prev_action_bits(bool v) noexcept { has_prev_action_bits_ = v; }

    [[nodiscard]] bool update_ai_state(uint64_t entity_key, std::string_view next_state, std::string& out_prev);
    [[nodiscard]] bool update_anim_state(uint64_t entity_key, std::string_view next_state, std::string& out_prev);
    [[nodiscard]] bool update_warp_state(uint64_t entity_key, std::string_view next_state, std::string& out_prev);
    [[nodiscard]] bool lookup_and_update_entity_pos(uint64_t entity_key,
                                                    WorldCoord3 next_pos,
                                                    WorldCoord3& out_prev_pos);

private:
    bool enabled_ = false;
    GameplayDebuggerConfig config_{};
    GameplayEventRing event_ring_{};

    std::vector<TickCheckpoint> cp_buffer_;
    uint32_t cp_head_ = 0u;
    uint32_t cp_count_ = 0u;
    uint64_t cp_evicted_ = 0ULL;

    std::string session_name_;
    std::string scene_name_;
    uint64_t scene_hash_ = 0ULL;
    uint64_t rng_seed_ = 0ULL;
    double fixed_dt_ = SimulationClock::kDefaultFixedDt;
    bool completed_ = false;
    std::string outcome_tag_;

    uint32_t prev_action_bits_ = 0u;
    bool has_prev_action_bits_ = false;
    std::unordered_map<uint64_t, std::string> prev_ai_states_;
    std::unordered_map<uint64_t, std::string> prev_anim_states_;
    std::unordered_map<uint64_t, std::string> prev_warp_states_;
    std::unordered_map<uint64_t, WorldCoord3> prev_entity_positions_;
};

// ============================================================================
// Deterministic `.sttrace` JSON Codec & Strict Validation
// ============================================================================

[[nodiscard]] Status validate_gameplay_trace(const GameplayTrace& trace);
[[nodiscard]] std::string serialize_gameplay_trace_json(const GameplayTrace& trace, bool pretty = true);
[[nodiscard]] Status save_gameplay_trace_atomic(const std::filesystem::path& path,
                                                const GameplayTrace& trace,
                                                bool pretty = true);
[[nodiscard]] Result<GameplayTrace> parse_gameplay_trace_json(std::string_view json_text);
[[nodiscard]] Result<GameplayTrace> load_gameplay_trace_file(const std::filesystem::path& path);

[[nodiscard]] scene::JsonValue gameplay_event_to_json(const GameplayEvent& ev);
[[nodiscard]] scene::JsonValue entity_checkpoint_sample_to_json(const EntityCheckpointSample& sample);
[[nodiscard]] scene::JsonValue tick_checkpoint_to_json(const TickCheckpoint& cp);
[[nodiscard]] scene::JsonValue gameplay_trace_metadata_to_json(const GameplayTraceMetadata& meta);

// ============================================================================
// Entity Trace & Timeline Queries
// ============================================================================

struct EntityTraceQuery {
    std::string entity_name;
    std::optional<uint64_t> from_tick;
    std::optional<uint64_t> to_tick;
    std::optional<GameplayEventCategory> category;
    uint32_t max_results = 256u;
};

struct EntityTimelinePoint {
    uint64_t tick = 0ULL;
    double sim_time = 0.0;
    WorldCoord3 world_pos{};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    std::string state_tag;
};

struct EntityTraceResult {
    std::string entity_name;
    bool found = false;
    uint64_t first_seen_tick = 0ULL;
    uint64_t last_seen_tick = 0ULL;
    double total_distance_m = 0.0;
    float max_speed_mps = 0.0f;
    uint64_t total_matching_samples = 0ULL;
    uint64_t total_matching_events = 0ULL;
    std::vector<EntityTimelinePoint> samples;
    std::vector<GameplayEvent> events;
};

[[nodiscard]] Result<EntityTraceResult> query_entity_trace(
    const GameplayTrace& trace,
    const EntityTraceQuery& query);
[[nodiscard]] scene::JsonValue entity_trace_result_to_json(const EntityTraceResult& res);

struct TimelineQuery {
    std::optional<uint64_t> from_tick;
    std::optional<uint64_t> to_tick;
    std::optional<GameplayEventCategory> category;
    std::string entity_name;
    std::string state_tag_contains;
    uint32_t max_results = 256u;
    bool include_checkpoints = false;
};

struct TimelineQueryResult {
    GameplayTraceMetadata metadata{};
    uint64_t total_matching_events = 0ULL;
    uint64_t total_matching_checkpoints = 0ULL;
    uint64_t first_tick = 0ULL;
    uint64_t last_tick = 0ULL;
    std::vector<std::pair<std::string, uint64_t>> category_counts;
    std::vector<GameplayEvent> events;
    std::vector<TickCheckpoint> checkpoints;
};

[[nodiscard]] Result<TimelineQueryResult> query_timeline(
    const GameplayTrace& trace,
    const TimelineQuery& query);
[[nodiscard]] scene::JsonValue timeline_query_result_to_json(const TimelineQueryResult& res);

// ============================================================================
// Automatic Expected-vs-Actual Divergence Diff
// ============================================================================

struct TraceDiffOptions {
    double pos_epsilon_m = 1e-4;
    float vel_epsilon_mps = 1e-3f;
    uint64_t context_window_ticks = 8ULL;
    uint32_t max_deltas = 256u;
};

struct EntityStateDelta {
    uint64_t tick = 0ULL;
    std::string entity_name;
    bool missing_in_actual = false;
    bool extra_in_actual = false;
    WorldCoord3 expected_pos{};
    WorldCoord3 actual_pos{};
    double pos_delta_m = 0.0;
    Float3 expected_vel{0.0f, 0.0f, 0.0f};
    Float3 actual_vel{0.0f, 0.0f, 0.0f};
    float vel_delta_mps = 0.0f;
    std::string expected_state_tag;
    std::string actual_state_tag;
};

struct EventDivergence {
    uint64_t tick = 0ULL;
    bool missing_in_actual = false; // true = present in expected only; false = extra in actual only
    GameplayEvent event{};
};

struct TraceDivergenceDiff {
    bool identical = true;
    bool has_divergence = false;
    uint64_t first_divergent_tick = 0ULL;
    std::string divergence_kind = "none";
    uint64_t expected_state_hash = 0ULL;
    uint64_t actual_state_hash = 0ULL;
    uint64_t expected_final_hash = 0ULL;
    uint64_t actual_final_hash = 0ULL;
    std::string expected_outcome;
    std::string actual_outcome;
    std::vector<EntityStateDelta> entity_deltas;
    std::vector<EventDivergence> event_divergences;
    uint64_t total_missing_events = 0ULL;
    uint64_t total_extra_events = 0ULL;
    uint64_t total_divergent_checkpoints = 0ULL;
    std::string summary;
};

[[nodiscard]] TraceDivergenceDiff diff_gameplay_traces(
    const GameplayTrace& expected,
    const GameplayTrace& actual,
    const TraceDiffOptions& opts = {});
[[nodiscard]] scene::JsonValue trace_divergence_diff_to_json(const TraceDivergenceDiff& diff);

// ============================================================================
// Automated Backward Root-Cause Failure Analyzer (`why_failed`)
// ============================================================================

struct WhyFailedQuery {
    std::string target_entity;
    std::string failure_tag;
    std::optional<uint64_t> failure_tick;
    uint32_t max_hypotheses = 5u;
};

struct RootCauseHypothesis {
    uint32_t rank = 1u;
    uint64_t tick = 0ULL;
    GameplayEventCategory category = GameplayEventCategory::Custom;
    std::string entity_name;
    float confidence = 0.0f;
    std::string kind;
    std::string summary;
    std::vector<uint64_t> evidence_event_seqs;
    std::vector<uint64_t> expected_event_seqs;
};

struct CausalAnalysisResult {
    bool failure_detected = false;
    uint64_t failure_tick = 0ULL;
    std::string failure_summary;
    bool used_baseline_diff = false;
    std::optional<uint64_t> first_divergent_tick;
    std::vector<uint64_t> causal_chain_event_seqs;
    std::vector<RootCauseHypothesis> hypotheses;
};

[[nodiscard]] CausalAnalysisResult analyze_why_failed(
    const GameplayTrace& actual,
    const GameplayTrace* optional_expected = nullptr,
    const WhyFailedQuery& query = {});
[[nodiscard]] scene::JsonValue causal_analysis_to_json(const CausalAnalysisResult& analysis);

// ============================================================================
// Minimal Deterministic Repro Bundle Exporter (Zero Host Paths / Atomic Durable)
// ============================================================================

struct ReproBundleRequest {
    std::filesystem::path out_dir;
    std::string bundle_name = "repro_bundle";
    const GameplayTrace* actual_trace = nullptr;
    const GameplayTrace* expected_trace = nullptr;
    const TraceDivergenceDiff* diff = nullptr;
    const CausalAnalysisResult* analysis = nullptr;
    std::optional<std::string> scene_stscene_text;
    std::filesystem::path scene_file_path;
    std::optional<ReplayData> replay_data;
    std::filesystem::path replay_file_path;
    WhyFailedQuery analysis_query{};
    std::vector<std::pair<std::string, std::string>> extra_files;
};

struct ReproBundleResult {
    std::filesystem::path manifest_path;
    std::vector<std::string> relative_files;
    uint64_t total_bytes_written = 0ULL;
    uint64_t actual_final_state_hash = 0ULL;
    std::optional<uint64_t> first_divergent_tick;
    std::string top_root_cause_summary;
};

[[nodiscard]] Status validate_repro_output_dir(const std::filesystem::path& out_dir);
[[nodiscard]] Status validate_repro_relative_filename(std::string_view rel_name);
[[nodiscard]] Result<ReproBundleResult> export_repro_bundle(const ReproBundleRequest& req);

} // namespace stratum::runtime
