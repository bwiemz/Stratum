#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/collab_world.hpp"
#include "stratum/world/pcg_environment.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
    #include <sys/types.h>
    #include <sys/wait.h>
    #include <unistd.h>
#endif

using namespace stratum;
using namespace stratum::world;

namespace {

namespace fs = std::filesystem;

std::string g_self_exe_path;

// NVMe-staged scratch directory inside STRATUM_BINARY_DIR (never /tmp RAM tmpfs).
struct NvmeScratchDir {
    fs::path path;

    explicit NvmeScratchDir(std::string_view tag) {
        static std::atomic<uint64_t> s_seq{1ULL};
        const uint64_t seq = s_seq.fetch_add(1ULL, std::memory_order_relaxed);
        const fs::path base = fs::path(STRATUM_BINARY_DIR) / "_collab_test_scratch";
        std::error_code ec;
        fs::create_directories(base, ec);
        path = base / std::format("{}_{}_{}", tag, core::os_pid(), seq);
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~NvmeScratchDir() {
        release_all_inproc_lease_handles(path);
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    NvmeScratchDir(const NvmeScratchDir&) = delete;
    NvmeScratchDir& operator=(const NvmeScratchDir&) = delete;
};

bool write_text_file(const fs::path& p, std::string_view content) {
    std::error_code ec;
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    return ofs.good();
}

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

scene::SceneEntity make_box_entity(std::string name,
                                   Float3 pos,
                                   Float3 scale = Float3{2.0f, 3.0f, 2.0f},
                                   Float4 albedo = Float4{0.65f, 0.55f, 0.45f, 1.0f},
                                   float roughness = 0.72f) {
    scene::SceneEntity e{};
    e.name = std::move(name);
    e.id = scene::EntityId::from_path("collab_test", e.name);
    e.pos = pos;
    e.scale = scale;
    e.mesh = "proc://cube";
    scene::SceneMaterial m{};
    m.albedo = albedo;
    m.roughness = roughness;
    m.metallic = 0.1f;
    e.material = m;
    return e;
}

// Bakes a real Rank-15 4x4 km (16 cells) PCG world at fast resolution=129 (exact 4x4 -> 33x33 tiles).
Result<PcgBakeResult> bake_fast_4x4km_pcg_world(const fs::path& world_dir, uint64_t seed = 42015ULL) {
    PcgEnvironmentSpec spec = make_pcg_preset_4x4km(seed);
    spec.resolution = 129u;
    spec.erosion.hydraulic_droplets = 2500u;
    spec.erosion.thermal_iterations = 4u;
    for (auto& r : spec.scatter_rules) {
        r.max_instances = std::min<uint32_t>(r.max_instances, 400u);
    }
    auto env_res = generate_pcg_environment(spec);
    if (!env_res) return std::unexpected(env_res.error());
    return bake_pcg_streaming_cells(*env_res, world_dir);
}

struct StressWorkerSummary {
    bool ok = false;
    uint32_t worker_idx = 0u;
    uint32_t disjoint_commits = 0u;
    uint32_t disjoint_lease_conflicts = 0u;
    uint32_t shared_commits = 0u;
    uint32_t shared_merge_commits = 0u;
    uint32_t shared_retries = 0u;
    uint64_t live_bytes = 0ULL;
    std::string error;
};

StressWorkerSummary run_collab_stress_worker(const fs::path& world_dir,
                                             uint32_t worker_idx,
                                             const fs::path& barrier_dir) {
    StressWorkerSummary sum{};
    sum.worker_idx = worker_idx;

    const std::string author = std::format("author_{}", worker_idx);
    const std::string session = std::format("sess_{}_{}", worker_idx, core::os_pid());

    // Signal readiness and wait (bounded!) for barrier go-flag so all 4 workers collide simultaneously
    if (!barrier_dir.empty()) {
        (void)write_text_file(barrier_dir / std::format("ready_{}.flag", worker_idx), "ready\n");
        const fs::path go_flag = barrier_dir / "go.flag";
        constexpr uint32_t kMaxWaitIters = 1500u; // 15s cap
        for (uint32_t i = 0u; i < kMaxWaitIters; ++i) {
            std::error_code ec;
            if (fs::exists(go_flag, ec) && !ec) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    {
        // Phase A: Zero-contention parallel disjoint cell & disjoint layer authoring
        const std::string own_cell = std::format("cell_{}_0", worker_idx);
        const std::string own_layer_on_shared_cell = std::format("worker_layer_{}", worker_idx);

        // 1. Lease + commit own cell's architecture layer (4 entities)
        AcquireLeaseRequest lreq_own{};
        lreq_own.scope = LeaseScope::CellLayer;
        lreq_own.cell_id = own_cell;
        lreq_own.layer_name = "architecture";
        lreq_own.author_id = author;
        lreq_own.session_id = session;
        lreq_own.ttl_ms = 60000ULL;
        lreq_own.hold_kernel_lock = true;

        LeaseConflictInfo lcf{};
        auto lres_own = acquire_lease(world_dir, lreq_own, &lcf);
        if (!lres_own) {
            ++sum.disjoint_lease_conflicts;
            sum.error = "Phase A own-cell lease failed: " + lres_own.error().message;
            return sum;
        }
        CollabLeaseGuard guard_own(world_dir, *lres_own);

        // 2. Simultaneously hold distinct layer lease on shared cell_0_0 (0 contention!)
        AcquireLeaseRequest lreq_shared_cell{};
        lreq_shared_cell.scope = LeaseScope::CellLayer;
        lreq_shared_cell.cell_id = "cell_0_0";
        lreq_shared_cell.layer_name = own_layer_on_shared_cell;
        lreq_shared_cell.author_id = author;
        lreq_shared_cell.session_id = session;
        lreq_shared_cell.ttl_ms = 60000ULL;
        lreq_shared_cell.hold_kernel_lock = true;

        auto lres_sc = acquire_lease(world_dir, lreq_shared_cell, &lcf);
        if (!lres_sc) {
            ++sum.disjoint_lease_conflicts;
            sum.error = "Phase A distinct-layer lease failed: " + lres_sc.error().message;
            return sum;
        }
        CollabLeaseGuard guard_sc(world_dir, *lres_sc);

        // Renew lease while held
        RenewLeaseRequest rreq{};
        rreq.lease_id = guard_own.lease().lease_id;
        rreq.author_id = author;
        rreq.cell_id = own_cell;
        rreq.ttl_ms = 60000ULL;
        if (auto rr = renew_lease(world_dir, rreq); !rr) {
            sum.error = "Phase A renew_lease failed: " + rr.error().message;
            return sum;
        }

        // Commit 4 entities to own_cell/architecture
        {
            CommitLayerRequest creq{};
            creq.cell_id = own_cell;
            creq.layer_name = "architecture";
            creq.author_id = author;
            creq.session_id = session;
            creq.lease_id = guard_own.lease().lease_id;
            creq.condition = scene::SceneWriteCondition::must_be_absent();
            creq.policy = CollabCommitPolicy::FailOnConflict;
            creq.scene.name = own_cell + "_arch";
            for (uint32_t k = 0u; k < 4u; ++k) {
                creq.scene.entities.push_back(make_box_entity(
                    std::format("W{}_OwnArch_{}", worker_idx, k),
                    Float3{static_cast<float>(worker_idx) * 20.0f + static_cast<float>(k) * 4.0f, 12.0f, 8.0f}));
            }
            auto cres = commit_layer(world_dir, creq);
            if (!cres) {
                sum.error = "Phase A own-cell commit failed: " + cres.error().message;
                return sum;
            }
            ++sum.disjoint_commits;
        }

        // Commit 4 entities to cell_0_0 / worker_layer_<w>
        {
            CommitLayerRequest creq{};
            creq.cell_id = "cell_0_0";
            creq.layer_name = own_layer_on_shared_cell;
            creq.layer_priority = 110 + static_cast<int32_t>(worker_idx) * 10;
            creq.has_explicit_priority = true;
            creq.author_id = author;
            creq.session_id = session;
            creq.lease_id = guard_sc.lease().lease_id;
            creq.condition = scene::SceneWriteCondition::must_be_absent();
            creq.policy = CollabCommitPolicy::FailOnConflict;
            creq.scene.name = "cell_0_0_" + own_layer_on_shared_cell;
            for (uint32_t k = 0u; k < 4u; ++k) {
                creq.scene.entities.push_back(make_box_entity(
                    std::format("W{}_SharedCellProp_{}", worker_idx, k),
                    Float3{-1800.0f + static_cast<float>(worker_idx) * 15.0f + static_cast<float>(k) * 3.0f,
                           15.0f,
                           -1800.0f + static_cast<float>(k) * 3.0f}));
            }
            auto cres = commit_layer(world_dir, creq);
            if (!cres) {
                sum.error = "Phase A shared-cell distinct-layer commit failed: " + cres.error().message;
                return sum;
            }
            ++sum.disjoint_commits;
        }

        guard_sc.release();
        guard_own.release();

        // Phase B: All 4 processes contend on the SAME shared (cell_1_1, gameplay_encounters) layer!
        // Each worker adds 3 unique encounter entities using optimistic CAS + 3-way merge.
        const fs::path shared_layer_path = world_dir / "layers" / "cell_1_1" / "gameplay_encounters.stlayer";
        for (uint32_t enc = 0u; enc < 3u; ++enc) {
            const std::string ent_name = std::format("W{}_Enc_{}", worker_idx, enc);
            bool committed_this = false;
            constexpr uint32_t kMaxAttempts = 60u;

            for (uint32_t attempt = 0u; attempt < kMaxAttempts; ++attempt) {
                // Read current base snapshot on disk (may be absent initially)
                scene::SceneDocument base_doc{};
                std::string base_rev;
                bool has_base = false;
                std::error_code ec;
                if (fs::exists(shared_layer_path, ec) && !ec) {
                    auto loaded = load_stlayer(shared_layer_path);
                    if (loaded) {
                        base_doc = loaded->scene;
                        base_rev = loaded->revision;
                        has_base = true;
                    } else {
                        ++sum.shared_retries;
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        continue;
                    }
                }

                // Acquire short Entity lease for our new entity (0 contention across distinct entities!)
                AcquireLeaseRequest ent_lreq{};
                ent_lreq.scope = LeaseScope::Entity;
                ent_lreq.cell_id = "cell_1_1";
                ent_lreq.layer_name = "gameplay_encounters";
                ent_lreq.entity_name = ent_name;
                ent_lreq.author_id = author;
                ent_lreq.session_id = session;
                ent_lreq.ttl_ms = 30000ULL;
                ent_lreq.hold_kernel_lock = true;

                auto ent_lease = acquire_lease(world_dir, ent_lreq);
                if (!ent_lease) {
                    ++sum.shared_retries;
                    std::this_thread::sleep_for(std::chrono::milliseconds(5 + (worker_idx * 3u + attempt) % 15u));
                    continue;
                }
                CollabLeaseGuard ent_guard(world_dir, *ent_lease);

                scene::SceneDocument next_doc = base_doc;
                next_doc.name = "cell_1_1_gameplay_encounters";
                next_doc.entities.push_back(make_box_entity(
                    ent_name,
                    Float3{-500.0f + static_cast<float>(worker_idx) * 25.0f + static_cast<float>(enc) * 5.0f,
                           10.0f,
                           -500.0f + static_cast<float>(enc) * 6.0f}));

                CommitLayerRequest creq{};
                creq.cell_id = "cell_1_1";
                creq.layer_name = "gameplay_encounters";
                creq.author_id = author;
                creq.session_id = session;
                creq.lease_id = ent_guard.lease().lease_id;
                creq.scene = std::move(next_doc);
                creq.policy = CollabCommitPolicy::Merge3Way;
                if (has_base) {
                    creq.condition = scene::SceneWriteCondition::expected(base_rev);
                    creq.base_scene = base_doc;
                } else {
                    creq.condition = scene::SceneWriteCondition::must_be_absent();
                }

                CommitConflictInfo cf{};
                auto cres = commit_layer(world_dir, creq, &cf);
                ent_guard.release();
                if (cres) {
                    ++sum.shared_commits;
                    if (cres->merged) ++sum.shared_merge_commits;
                    committed_this = true;
                    break;
                }
                ++sum.shared_retries;
                std::this_thread::sleep_for(std::chrono::milliseconds(5 + (worker_idx * 7u + attempt) % 20u));
            }
            if (!committed_this) {
                sum.error = "Phase B failed committing " + ent_name + " within retry cap";
                return sum;
            }
        }
        release_all_inproc_lease_handles(world_dir);
    }

    sum.live_bytes = MemoryTracker::total_live_bytes();
    sum.ok = (sum.live_bytes == 0ULL);
    if (!sum.ok) {
        sum.error = std::format("Worker {} leaked {} bytes", worker_idx, sum.live_bytes);
    }
    return sum;
}

#if !defined(_WIN32)
int run_live_lease_child_mode(const fs::path& world_dir,
                              const fs::path& ready_flag,
                              const fs::path& stop_flag,
                              uint64_t ttl_ms) {
    {
        AcquireLeaseRequest req{};
        req.scope = LeaseScope::CellLayer;
        req.cell_id = "cell_0_0";
        req.layer_name = "live_guard_layer";
        req.author_id = "live_child_author";
        req.session_id = "live_child_sess";
        req.ttl_ms = ttl_ms;
        req.hold_kernel_lock = true;

        auto lres = acquire_lease(world_dir, req);
        if (!lres) {
            std::fprintf(stderr, "live child acquire failed: %s\n", lres.error().message.c_str());
            return 2;
        }
        (void)write_text_file(ready_flag, lres->lease_id + "\n");

        // Hold lease WITHOUT releasing until parent signals stop (bounded 10s max), then exit abruptly
        // without calling release_lease() so kernel releases flock on process exit!
        constexpr uint32_t kMaxPolls = 1000u;
        for (uint32_t i = 0u; i < kMaxPolls; ++i) {
            std::error_code ec;
            if (fs::exists(stop_flag, ec) && !ec) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    // Intentionally exit without deleting the .lease file to test dead-owner expired reclamation!
    return 0;
}
#endif

} // namespace

// ============================================================================
// Test 1: Baked 4x4 km PCG World (16 Cells) + Multi-Layer Composition +
//         WorldStreamer + SimulationSession Runtime Parity (live_bytes == 0)
// ============================================================================

STRATUM_TEST(collab_world_pcg_4x4km_multilayer_compose_and_runtime_stream) {
    NvmeScratchDir work("pcg4x4_compose");
    {
        const fs::path world_dir = work.path / "world_4x4km";
        auto bake_res = bake_fast_4x4km_pcg_world(world_dir);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_EQ(bake_res->baked_cell_count, 16u);

        auto init_res = init_collab_world(world_dir);
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) return;
        STRATUM_EXPECT_EQ(init_res->cell_ids.size(), 16u);

        // Verify world.stworld contains zero host absolute paths
        const std::string stworld_txt = read_text_file(world_dir / "world.stworld");
        STRATUM_EXPECT_TRUE(stworld_txt.find(work.path.string()) == std::string::npos);
        STRATUM_EXPECT_TRUE(stworld_txt.find("\"collab\"") != std::string::npos);

        // Commit 4 ordered layers onto cell_0_0: architecture (100), lighting (200), gameplay_encounters (300), vfx_dressing (500)
        auto commit_simple = [&](const std::string& lname,
                                 const std::string& author,
                                 std::vector<scene::SceneEntity> ents,
                                 std::vector<scene::SceneLight> lights = {},
                                 std::vector<std::string> removed = {}) -> std::string {
            CommitLayerRequest req{};
            req.cell_id = "cell_0_0";
            req.layer_name = lname;
            req.author_id = author;
            req.session_id = "sess_" + author;
            req.condition = scene::SceneWriteCondition::must_be_absent();
            req.policy = CollabCommitPolicy::FailOnConflict;
            req.scene.name = "cell_0_0_" + lname;
            req.scene.entities = std::move(ents);
            req.scene.lights = std::move(lights);
            req.removed_entities = std::move(removed);
            auto r = commit_layer(world_dir, req);
            STRATUM_EXPECT_TRUE(r.has_value());
            return r ? r->layer.revision : std::string{};
        };

        const std::string rev_arch = commit_simple("architecture", "alice", {
            make_box_entity("CitadelKeep", Float3{-1500.0f, 30.0f, -1500.0f}, Float3{10.0f, 18.0f, 10.0f}),
            make_box_entity("SharedPillar", Float3{-1480.0f, 25.0f, -1500.0f}, Float3{2.0f, 6.0f, 2.0f}),
            make_box_entity("ObsoleteRuin", Float3{-1470.0f, 25.0f, -1500.0f}, Float3{3.0f, 3.0f, 3.0f}),
        });
        STRATUM_EXPECT_TRUE(rev_arch.starts_with("sha256:"));

        scene::SceneLight lantern{};
        lantern.name = "KeepLantern";
        lantern.type = "point";
        lantern.pos = Float3{-1500.0f, 42.0f, -1500.0f};
        lantern.color = Float3{1.0f, 0.85f, 0.55f};
        lantern.intensity = 12.0f;
        lantern.range = 40.0f;
        const std::string rev_light = commit_simple("lighting", "bob", {
            make_box_entity("LanternMount", Float3{-1500.0f, 41.0f, -1500.0f}, Float3{0.5f, 0.5f, 0.5f})
        }, {lantern});
        STRATUM_EXPECT_TRUE(rev_light.starts_with("sha256:"));

        // gameplay_encounters (priority 300) overrides SharedPillar from architecture (100) AND removes ObsoleteRuin!
        const std::string rev_enc = commit_simple("gameplay_encounters", "carol", {
            make_box_entity("GuardSpawner_01", Float3{-1490.0f, 25.0f, -1490.0f}, Float3{1.5f, 2.0f, 1.5f}),
            make_box_entity("SharedPillar", Float3{-1480.0f, 28.0f, -1500.0f}, Float3{3.0f, 9.0f, 3.0f})
        }, {}, {"ObsoleteRuin"});
        STRATUM_EXPECT_TRUE(rev_enc.starts_with("sha256:"));

        scene::SceneEntity brazier = make_box_entity("BrazierVfx", Float3{-1495.0f, 31.0f, -1500.0f});
        scene::SceneParticleEmitter pe{};
        pe.max_particles = 64u;
        pe.spawn_rate = 12.0f;
        pe.enabled = true;
        brazier.particle_emitter = pe;
        const std::string rev_vfx = commit_simple("vfx_dressing", "dave", {std::move(brazier)});
        STRATUM_EXPECT_TRUE(rev_vfx.starts_with("sha256:"));

        // Compose cell_0_0 deterministically
        auto comp_res = compose_cell_scene(world_dir, "cell_0_0");
        STRATUM_EXPECT_TRUE(comp_res.has_value());
        if (!comp_res) return;

        // Deterministic layer priority order
        STRATUM_EXPECT_EQ(comp_res->applied_layers.size(), 4u);
        if (comp_res->applied_layers.size() == 4u) {
            STRATUM_EXPECT_EQ(comp_res->applied_layers[0], std::string("architecture"));
            STRATUM_EXPECT_EQ(comp_res->applied_layers[1], std::string("lighting"));
            STRATUM_EXPECT_EQ(comp_res->applied_layers[2], std::string("gameplay_encounters"));
            STRATUM_EXPECT_EQ(comp_res->applied_layers[3], std::string("vfx_dressing"));
        }

        // Verify provenance + override + tombstone removal
        STRATUM_EXPECT_TRUE(comp_res->entity_provenance.contains("CitadelKeep"));
        STRATUM_EXPECT_EQ(comp_res->entity_provenance.at("CitadelKeep").author_id, std::string("alice"));
        STRATUM_EXPECT_EQ(comp_res->entity_provenance.at("CitadelKeep").layer_name, std::string("architecture"));
        STRATUM_EXPECT_EQ(comp_res->entity_provenance.at("CitadelKeep").revision, rev_arch);

        STRATUM_EXPECT_TRUE(comp_res->entity_provenance.contains("SharedPillar"));
        STRATUM_EXPECT_EQ(comp_res->entity_provenance.at("SharedPillar").author_id, std::string("carol"));
        STRATUM_EXPECT_EQ(comp_res->entity_provenance.at("SharedPillar").layer_name, std::string("gameplay_encounters"));
        STRATUM_EXPECT_FALSE(comp_res->entity_provenance.contains("ObsoleteRuin"));

        STRATUM_EXPECT_TRUE(comp_res->entity_provenance.contains("BrazierVfx"));
        STRATUM_EXPECT_EQ(comp_res->entity_provenance.at("BrazierVfx").author_id, std::string("dave"));
        STRATUM_EXPECT_EQ(comp_res->entity_provenance.at("BrazierVfx").layer_name, std::string("vfx_dressing"));

        bool found_keep = false;
        bool found_ruin = false;
        float shared_pillar_y = 0.0f;
        for (const auto& e : comp_res->scene.entities) {
            if (e.name == "CitadelKeep") found_keep = true;
            if (e.name == "ObsoleteRuin") found_ruin = true;
            if (e.name == "SharedPillar") shared_pillar_y = e.pos.y;
        }
        STRATUM_EXPECT_TRUE(found_keep);
        STRATUM_EXPECT_FALSE(found_ruin);
        STRATUM_EXPECT_NEAR(shared_pillar_y, 28.0f, 1e-4f);

        // 1. Load composed cell directly into SimulationSession and step ticks!
        {
            runtime::SimulationSession sim;
            runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.enable_scripts = false;
            scfg.enable_ui = false;
            STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(sim.load_scene_document(comp_res->scene, comp_res->cell_base_dir).has_value());
            STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("CitadelKeep"));
            STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("GuardSpawner_01"));
            STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("BrazierVfx"));
            STRATUM_EXPECT_FALSE(sim.entity_map().entities.contains("ObsoleteRuin"));
            for (uint32_t t = 0u; t < 10u; ++t) {
                STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / 60.0f).has_value());
            }
            sim.shutdown();
        }

        // 2. Stream collaborative world via WorldStreamer (transparent live .stlayer composition!)
        {
            ecs::World ecs_world;
            assets::AssetRegistry asset_reg;
            physics::PhysicsWorld phys_world;
            scene::EntityMap emap;
            JobSystem jobs(2u);
            runtime::WorldStreamer streamer;
            runtime::WorldStreamerConfig wcfg{};
            wcfg.deterministic_sync = true;
            STRATUM_EXPECT_TRUE(streamer.init_from_file(
                world_dir / "world.stpartition",
                ecs_world, asset_reg, &phys_world, &emap, &jobs, {}, wcfg).has_value());

            // Position streaming source inside cell_0_0 ([-2000, -1000] x [-2000, -1000])
            streamer.set_primary_source(Vec3(-1500.0f, 30.0f, -1500.0f));
            for (uint32_t f = 0u; f < 6u; ++f) {
                STRATUM_EXPECT_TRUE(streamer.update().has_value());
            }
            STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
            STRATUM_EXPECT_TRUE(emap.entities.contains("CitadelKeep"));
            STRATUM_EXPECT_TRUE(emap.entities.contains("GuardSpawner_01"));
            STRATUM_EXPECT_TRUE(emap.entities.contains("BrazierVfx"));
            STRATUM_EXPECT_FALSE(emap.entities.contains("ObsoleteRuin"));

            streamer.shutdown();
            phys_world.clear();
            ecs_world.clear();
            asset_reg.clear();
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 2: Fine-Grained Kernel-Backed Lease Isolation, Overlap Conflicts,
//         Live-Owner Non-Theft & Dead-Owner Expired Reclamation
// ============================================================================

STRATUM_TEST(collab_world_fine_grained_leases_and_live_owner_protection) {
    NvmeScratchDir work("leases");
    {
        const fs::path world_dir = work.path / "lease_world";
        auto bake_res = bake_fast_4x4km_pcg_world(world_dir);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_TRUE(init_collab_world(world_dir).has_value());

        auto make_cl_req = [](std::string cell, std::string layer, std::string author, std::string sess,
                              uint64_t ttl = 60000ULL, bool hold = true) {
            AcquireLeaseRequest r{};
            r.scope = LeaseScope::CellLayer;
            r.cell_id = std::move(cell);
            r.layer_name = std::move(layer);
            r.author_id = std::move(author);
            r.session_id = std::move(sess);
            r.ttl_ms = ttl;
            r.hold_kernel_lock = hold;
            return r;
        };
        auto make_en_req = [](std::string cell, std::string layer, std::string entity,
                              std::string author, std::string sess, uint64_t ttl = 60000ULL) {
            AcquireLeaseRequest r{};
            r.scope = LeaseScope::Entity;
            r.cell_id = std::move(cell);
            r.layer_name = std::move(layer);
            r.entity_name = std::move(entity);
            r.author_id = std::move(author);
            r.session_id = std::move(sess);
            r.ttl_ms = ttl;
            r.hold_kernel_lock = true;
            return r;
        };

        // 1. 4 simultaneous disjoint leases succeed with 0 contention
        auto l1 = acquire_lease(world_dir, make_cl_req("cell_0_0", "architecture", "alice", "s1"));
        auto l2 = acquire_lease(world_dir, make_cl_req("cell_0_0", "lighting", "bob", "s2"));
        auto l3 = acquire_lease(world_dir, make_en_req("cell_0_1", "architecture", "Watchtower_A", "carol", "s3"));
        auto l4 = acquire_lease(world_dir, make_en_req("cell_0_1", "architecture", "Watchtower_B", "dave", "s4"));

        STRATUM_EXPECT_TRUE(l1.has_value());
        STRATUM_EXPECT_TRUE(l2.has_value());
        STRATUM_EXPECT_TRUE(l3.has_value());
        STRATUM_EXPECT_TRUE(l4.has_value());
        if (!l1 || !l2 || !l3 || !l4) return;

        ListLeasesFilter active_flt{};
        active_flt.active_only = true;
        auto all_leases = list_leases(world_dir, active_flt);
        STRATUM_EXPECT_TRUE(all_leases.has_value());
        if (all_leases) STRATUM_EXPECT_EQ(all_leases->size(), 4u);

        // 2. Overlapping CellLayer vs CellLayer returns structured Conflict naming holder
        LeaseConflictInfo cf{};
        auto dup_cl = acquire_lease(world_dir, make_cl_req("cell_0_0", "architecture", "bob", "s2"), &cf);
        STRATUM_EXPECT_FALSE(dup_cl.has_value());
        STRATUM_EXPECT_EQ(dup_cl.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(cf.holder_author_id, std::string("alice"));
        STRATUM_EXPECT_EQ(cf.lease_id, l1->lease_id);
        STRATUM_EXPECT_TRUE(cf.expires_epoch_ms >= l1->acquired_epoch_ms);

        // 3. Entity lease overlapping active CellLayer on same cell+layer returns Conflict naming alice
        cf = {};
        auto ent_vs_cl = acquire_lease(world_dir, make_en_req("cell_0_0", "architecture", "NewGate", "eve", "s5"), &cf);
        STRATUM_EXPECT_FALSE(ent_vs_cl.has_value());
        STRATUM_EXPECT_EQ(ent_vs_cl.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(cf.holder_author_id, std::string("alice"));
        STRATUM_EXPECT_EQ(cf.lease_id, l1->lease_id);

        // 4. Symmetric: CellLayer lease overlapping active Entity lease on cell_0_1/architecture conflicts
        cf = {};
        auto cl_vs_ent = acquire_lease(world_dir, make_cl_req("cell_0_1", "architecture", "eve", "s5"), &cf);
        STRATUM_EXPECT_FALSE(cl_vs_ent.has_value());
        STRATUM_EXPECT_EQ(cl_vs_ent.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(cf.holder_author_id == "carol" || cf.holder_author_id == "dave");

        // 5. Wrong author cannot renew or release alice's lease
        auto bad_ren = renew_lease(world_dir, RenewLeaseRequest{
            l1->lease_id, "bob", "cell_0_0", 60000ULL});
        STRATUM_EXPECT_FALSE(bad_ren.has_value());
        STRATUM_EXPECT_EQ(bad_ren.error().code, ErrorCode::Conflict);

        auto bad_rel = release_lease(world_dir, ReleaseLeaseRequest{
            l1->lease_id, "bob", "cell_0_0"});
        STRATUM_EXPECT_FALSE(bad_rel.has_value());
        STRATUM_EXPECT_EQ(bad_rel.error().code, ErrorCode::Conflict);

        // 6. Owner renew extends expires_epoch_ms; release cleans up
        auto good_ren = renew_lease(world_dir, RenewLeaseRequest{
            l1->lease_id, "alice", "cell_0_0", 120000ULL});
        STRATUM_EXPECT_TRUE(good_ren.has_value());
        if (good_ren) STRATUM_EXPECT_TRUE(good_ren->expires_epoch_ms >= l1->expires_epoch_ms);

        STRATUM_EXPECT_TRUE(release_lease(world_dir, {l1->lease_id, "alice", "cell_0_0"}).has_value());
        STRATUM_EXPECT_TRUE(release_lease(world_dir, {l2->lease_id, "bob", "cell_0_0"}).has_value());
        STRATUM_EXPECT_TRUE(release_lease(world_dir, {l3->lease_id, "carol", "cell_0_1"}).has_value());
        STRATUM_EXPECT_TRUE(release_lease(world_dir, {l4->lease_id, "dave", "cell_0_1"}).has_value());

        // 7. Live-process ownership prevents lease theft EVEN PAST TTL!
        auto short_live = acquire_lease(world_dir, make_cl_req("cell_0_0", "vfx_dressing", "alice", "live_s", 100ULL, true));
        STRATUM_EXPECT_TRUE(short_live.has_value());
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        cf = {};
        auto steal_try = acquire_lease(world_dir, make_cl_req("cell_0_0", "vfx_dressing", "mallory", "evil_s"), &cf);
        STRATUM_EXPECT_FALSE(steal_try.has_value());
        STRATUM_EXPECT_EQ(steal_try.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(cf.holder_author_id, std::string("alice"));
        if (short_live) {
            STRATUM_EXPECT_TRUE(release_lease(world_dir, {short_live->lease_id, "alice", "cell_0_0"}).has_value());
        }

        // 8. Dead-owner genuinely expired lease reclaims cleanly!
        {
            CollabLease dead_lease{};
            dead_lease.lease_id = "lease-dead-999999-0000000000000001";
            dead_lease.scope = LeaseScope::CellLayer;
            dead_lease.cell_id = "cell_2_2";
            dead_lease.layer_name = "audio_zones";
            dead_lease.author_id = "crashed_user";
            dead_lease.session_id = "crashed_sess";
            dead_lease.holder_pid = 99999999ULL; // dead PID
            dead_lease.holder_host = core::os_hostname();
            const uint64_t now_ms = collab_now_epoch_ms();
            dead_lease.acquired_epoch_ms = (now_ms > 20000ULL) ? (now_ms - 20000ULL) : 1000ULL;
            dead_lease.renewed_epoch_ms = dead_lease.acquired_epoch_ms;
            dead_lease.expires_epoch_ms = (now_ms > 5000ULL) ? (now_ms - 5000ULL) : 2000ULL;
            dead_lease.ttl_ms = 1000ULL;
            dead_lease.hold_kernel_lock = true;

            const fs::path stale_file = world_dir / ".stratum_leases" / "stale_dead_audio.lease";
            STRATUM_EXPECT_TRUE(write_text_file(stale_file, serialize_stlease_json(dead_lease, 2) + "\n"));

            auto reclaimed = acquire_lease(world_dir, make_cl_req("cell_2_2", "audio_zones", "new_owner", "fresh_s"));
            STRATUM_EXPECT_TRUE(reclaimed.has_value());
            if (reclaimed) {
                STRATUM_EXPECT_EQ(reclaimed->author_id, std::string("new_owner"));
                STRATUM_EXPECT_TRUE(release_lease(world_dir, {reclaimed->lease_id, "new_owner", "cell_2_2"}).has_value());
            }
        }

#if !defined(_WIN32)
        // 9. Real OS child process: live-child lease cannot be stolen past TTL; once child exits without
        //    releasing, parent cleanly reclaims after TTL!
        if (!g_self_exe_path.empty()) {
            const fs::path ready_flag = work.path / "child_ready.flag";
            const fs::path stop_flag = work.path / "child_stop.flag";
            const pid_t cpid = ::fork();
            if (cpid == 0) {
                std::string arg0 = g_self_exe_path;
                std::string arg1 = "--collab-live-lease-child";
                std::string arg2 = world_dir.string();
                std::string arg3 = ready_flag.string();
                std::string arg4 = stop_flag.string();
                std::string arg5 = "120";
                char* argv_exec[] = {arg0.data(), arg1.data(), arg2.data(), arg3.data(), arg4.data(), arg5.data(), nullptr};
                ::execv(g_self_exe_path.c_str(), argv_exec);
                ::_exit(127);
            }
            STRATUM_EXPECT_TRUE(cpid > 0);
            if (cpid > 0) {
                for (uint32_t w = 0u; w < 500u; ++w) {
                    std::error_code ec;
                    if (fs::exists(ready_flag, ec) && !ec) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                STRATUM_EXPECT_TRUE(fs::exists(ready_flag));
                // Wait past 120ms TTL while child is STILL ALIVE holding flock
                std::this_thread::sleep_for(std::chrono::milliseconds(180));
                LeaseConflictInfo ccf{};
                auto steal_live_child = acquire_lease(
                    world_dir, make_cl_req("cell_0_0", "live_guard_layer", "parent_thief", "ps1"), &ccf);
                STRATUM_EXPECT_FALSE(steal_live_child.has_value());
                STRATUM_EXPECT_EQ(steal_live_child.error().code, ErrorCode::Conflict);
                STRATUM_EXPECT_EQ(ccf.holder_author_id, std::string("live_child_author"));

                // Stop child (it exits WITHOUT releasing) -> waitpid -> now expired & dead -> reclaims cleanly!
                STRATUM_EXPECT_TRUE(write_text_file(stop_flag, "stop\n"));
                int status = 0;
                (void)::waitpid(cpid, &status, 0);
                STRATUM_EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);

                auto reclaimed_child = acquire_lease(
                    world_dir, make_cl_req("cell_0_0", "live_guard_layer", "parent_reclaimer", "ps2"));
                STRATUM_EXPECT_TRUE(reclaimed_child.has_value());
                if (reclaimed_child) {
                    STRATUM_EXPECT_TRUE(release_lease(world_dir, {reclaimed_child->lease_id, "parent_reclaimer", "cell_0_0"}).has_value());
                }
            }
        }
#endif
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 3: Multi-Author 3-Way Layer Merge, MustBeAbsent CAS & Explicit Conflict
//         Resolution (AcceptLocal, AcceptRemote, ManualOverride) + Provenance
// ============================================================================

STRATUM_TEST(collab_world_three_way_merge_provenance_and_conflict_resolution) {
    NvmeScratchDir work("merge3way");
    {
        const fs::path world_dir = work.path / "merge_world";
        auto bake_res = bake_fast_4x4km_pcg_world(world_dir);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_TRUE(init_collab_world(world_dir).has_value());

        // Base rev1: Keep_01
        scene::SceneDocument base_doc{};
        base_doc.name = "cell_0_0_arch";
        base_doc.entities.push_back(make_box_entity("Keep_01", Float3{0.0f, 5.0f, 0.0f}, Float3{4.0f, 8.0f, 4.0f},
                                                    Float4{0.5f, 0.5f, 0.5f, 1.0f}, 0.6f));
        CommitLayerRequest init_req{};
        init_req.cell_id = "cell_0_0";
        init_req.layer_name = "architecture";
        init_req.author_id = "seed_author";
        init_req.condition = scene::SceneWriteCondition::must_be_absent();
        init_req.policy = CollabCommitPolicy::FailOnConflict;
        init_req.scene = base_doc;
        auto r1 = commit_layer(world_dir, init_req);
        STRATUM_EXPECT_TRUE(r1.has_value());
        if (!r1) return;
        const std::string rev1 = r1->layer.revision;

        // MustBeAbsent conflict when layer already exists
        CommitConflictInfo absent_cf{};
        auto dup_save = commit_layer(world_dir, init_req, &absent_cf);
        STRATUM_EXPECT_FALSE(dup_save.has_value());
        STRATUM_EXPECT_EQ(dup_save.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(absent_cf.is_revision_conflict);
        STRATUM_EXPECT_TRUE(absent_cf.revision_conflict.target_already_exists);
        STRATUM_EXPECT_EQ(absent_cf.revision_conflict.actual_revision, rev1);

        // Alice commits rev2: moves Keep_01.pos & adds AliceTower
        scene::SceneDocument alice_doc = base_doc;
        alice_doc.entities[0].pos = Float3{12.0f, 5.0f, 0.0f};
        alice_doc.entities.push_back(make_box_entity("AliceTower", Float3{20.0f, 10.0f, 0.0f}));
        CommitLayerRequest alice_req{};
        alice_req.cell_id = "cell_0_0";
        alice_req.layer_name = "architecture";
        alice_req.author_id = "alice";
        alice_req.condition = scene::SceneWriteCondition::expected(rev1);
        alice_req.policy = CollabCommitPolicy::FailOnConflict;
        alice_req.scene = alice_doc;
        auto r2 = commit_layer(world_dir, alice_req);
        STRATUM_EXPECT_TRUE(r2.has_value());
        if (!r2) return;
        const std::string rev2 = r2->layer.revision;

        // Bob (starting from stale rev1 WITHOUT passing base_scene -> uses archived rev1 history!)
        // edits Keep_01.material.roughness & adds BobBarracks -> disjoint 3-way merge succeeds cleanly!
        scene::SceneDocument bob_doc = base_doc;
        bob_doc.entities[0].material->roughness = 0.22f;
        bob_doc.entities.push_back(make_box_entity("BobBarracks", Float3{-20.0f, 6.0f, 0.0f}));

        // First fail under FailOnConflict
        CommitLayerRequest bob_fail{};
        bob_fail.cell_id = "cell_0_0";
        bob_fail.layer_name = "architecture";
        bob_fail.author_id = "bob";
        bob_fail.condition = scene::SceneWriteCondition::expected(rev1);
        bob_fail.policy = CollabCommitPolicy::FailOnConflict;
        bob_fail.scene = bob_doc;
        CommitConflictInfo cas_cf{};
        auto bob_fail_res = commit_layer(world_dir, bob_fail, &cas_cf);
        STRATUM_EXPECT_FALSE(bob_fail_res.has_value());
        STRATUM_EXPECT_EQ(bob_fail_res.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(cas_cf.is_revision_conflict);
        STRATUM_EXPECT_EQ(cas_cf.revision_conflict.actual_revision, rev2);

        // Now commit with Merge3Way -> clean automatic merge preserving BOTH authors + field provenance!
        CommitLayerRequest bob_merge = bob_fail;
        bob_merge.policy = CollabCommitPolicy::Merge3Way;
        auto r3 = commit_layer(world_dir, bob_merge);
        STRATUM_EXPECT_TRUE(r3.has_value());
        if (!r3) return;
        STRATUM_EXPECT_TRUE(r3->merged);
        STRATUM_EXPECT_EQ(r3->layer.scene.entities.size(), 3u);

        bool saw_keep = false, saw_alice = false, saw_bob = false;
        for (const auto& e : r3->layer.scene.entities) {
            if (e.name == "Keep_01") {
                saw_keep = true;
                STRATUM_EXPECT_NEAR(e.pos.x, 12.0f, 1e-4f);
                STRATUM_EXPECT_TRUE(e.material.has_value());
                if (e.material) STRATUM_EXPECT_NEAR(e.material->roughness, 0.22f, 1e-4f);
            } else if (e.name == "AliceTower") {
                saw_alice = true;
            } else if (e.name == "BobBarracks") {
                saw_bob = true;
            }
        }
        STRATUM_EXPECT_TRUE(saw_keep && saw_alice && saw_bob);

        // Verify per-entity & per-field provenance on merged layer
        bool found_pos_alice = false, found_rough_bob = false;
        bool alice_tower_prov = false, bob_barracks_prov = false;
        for (const EntityProvenance& ep : r3->layer.provenance) {
            if (ep.entity_name == "AliceTower" && ep.author_id == "alice") alice_tower_prov = true;
            if (ep.entity_name == "BobBarracks" && ep.author_id == "bob") bob_barracks_prov = true;
            if (ep.entity_name == "Keep_01") {
                for (const FieldProvenance& fp : ep.fields) {
                    if (fp.field_path == "pos" && fp.author_id == "alice") found_pos_alice = true;
                    if (fp.field_path == "material.roughness" && fp.author_id == "bob") found_rough_bob = true;
                }
            }
        }
        STRATUM_EXPECT_TRUE(alice_tower_prov);
        STRATUM_EXPECT_TRUE(bob_barracks_prov);
        STRATUM_EXPECT_TRUE(found_pos_alice);
        STRATUM_EXPECT_TRUE(found_rough_bob);

        // True overlapping field conflicts on Gate (pos, scale, rot) + AcceptLocal / AcceptRemote / ManualOverride
        const std::string rev3 = r3->layer.revision;
        scene::SceneDocument gate_base = r3->layer.scene;
        gate_base.entities.push_back(make_box_entity("Gate", Float3{0.0f, 0.0f, 0.0f}, Float3{1.0f, 1.0f, 1.0f}));
        CommitLayerRequest gate_seed{};
        gate_seed.cell_id = "cell_0_0";
        gate_seed.layer_name = "architecture";
        gate_seed.author_id = "seed_author";
        gate_seed.condition = scene::SceneWriteCondition::expected(rev3);
        gate_seed.scene = gate_base;
        auto r4 = commit_layer(world_dir, gate_seed);
        STRATUM_EXPECT_TRUE(r4.has_value());
        if (!r4) return;
        const std::string rev4 = r4->layer.revision;

        // Alice edits Gate pos/scale/rot
        scene::SceneDocument gate_alice = gate_base;
        gate_alice.entities.back().pos = Float3{5.0f, 0.0f, 0.0f};
        gate_alice.entities.back().scale = Float3{2.0f, 2.0f, 2.0f};
        gate_alice.entities.back().rot = Float3{0.0f, 45.0f, 0.0f};
        CommitLayerRequest gate_a_req{};
        gate_a_req.cell_id = "cell_0_0";
        gate_a_req.layer_name = "architecture";
        gate_a_req.author_id = "alice";
        gate_a_req.condition = scene::SceneWriteCondition::expected(rev4);
        gate_a_req.scene = gate_alice;
        auto r5 = commit_layer(world_dir, gate_a_req);
        STRATUM_EXPECT_TRUE(r5.has_value());
        if (!r5) return;

        // Bob conflicts on all 3 fields from rev4
        scene::SceneDocument gate_bob = gate_base;
        gate_bob.entities.back().pos = Float3{9.0f, 0.0f, 0.0f};
        gate_bob.entities.back().scale = Float3{3.0f, 3.0f, 3.0f};
        gate_bob.entities.back().rot = Float3{0.0f, 90.0f, 0.0f};

        CommitLayerRequest gate_b_req{};
        gate_b_req.cell_id = "cell_0_0";
        gate_b_req.layer_name = "architecture";
        gate_b_req.author_id = "bob";
        gate_b_req.condition = scene::SceneWriteCondition::expected(rev4);
        gate_b_req.policy = CollabCommitPolicy::Merge3Way;
        gate_b_req.scene = gate_bob;

        CommitConflictInfo mcf{};
        auto conflict_res = commit_layer(world_dir, gate_b_req, &mcf);
        STRATUM_EXPECT_FALSE(conflict_res.has_value());
        STRATUM_EXPECT_EQ(conflict_res.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(mcf.is_merge_conflict);
        STRATUM_EXPECT_EQ(mcf.field_conflicts.size(), 3u);
        for (const auto& fc : mcf.field_conflicts) {
            STRATUM_EXPECT_EQ(fc.entity_name, std::string("Gate"));
            STRATUM_EXPECT_EQ(fc.local_author, std::string("bob"));
            STRATUM_EXPECT_EQ(fc.remote_author, std::string("alice"));
        }

        // Resolve explicitly: pos=AcceptLocal, scale=AcceptRemote, rot=ManualOverride([0,180,0])
        scene::JsonValue manual_rot = scene::JsonValue::make_array();
        manual_rot.push_back(0.0);
        manual_rot.push_back(180.0);
        manual_rot.push_back(0.0);
        gate_b_req.resolutions = {
            CollabConflictResolution{"Gate", "pos", ConflictResolutionChoice::AcceptLocal, {}, std::nullopt},
            CollabConflictResolution{"Gate", "scale", ConflictResolutionChoice::AcceptRemote, {}, std::nullopt},
            CollabConflictResolution{"Gate", "rot", ConflictResolutionChoice::ManualOverride, manual_rot, std::nullopt},
        };
        auto resolved_res = commit_layer(world_dir, gate_b_req);
        STRATUM_EXPECT_TRUE(resolved_res.has_value());
        if (!resolved_res) return;
        STRATUM_EXPECT_EQ(resolved_res->resolved_conflict_count, 3u);

        bool verified_gate = false;
        for (const auto& e : resolved_res->layer.scene.entities) {
            if (e.name == "Gate") {
                verified_gate = true;
                STRATUM_EXPECT_NEAR(e.pos.x, 9.0f, 1e-4f);     // AcceptLocal (bob)
                STRATUM_EXPECT_NEAR(e.scale.x, 2.0f, 1e-4f);   // AcceptRemote (alice)
                STRATUM_EXPECT_NEAR(e.rot.y, 180.0f, 1e-4f);   // ManualOverride (bob)
            }
        }
        STRATUM_EXPECT_TRUE(verified_gate);

        bool gate_scale_alice = false, gate_pos_bob = false, gate_rot_bob = false;
        for (const EntityProvenance& ep : resolved_res->layer.provenance) {
            if (ep.entity_name != "Gate") continue;
            for (const FieldProvenance& fp : ep.fields) {
                if (fp.field_path == "scale" && fp.author_id == "alice") gate_scale_alice = true;
                if (fp.field_path == "pos" && fp.author_id == "bob") gate_pos_bob = true;
                if (fp.field_path == "rot" && fp.author_id == "bob") gate_rot_bob = true;
            }
        }
        STRATUM_EXPECT_TRUE(gate_scale_alice);
        STRATUM_EXPECT_TRUE(gate_pos_bob);
        STRATUM_EXPECT_TRUE(gate_rot_bob);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 4: REAL 4-OS-Process Simultaneous Collaborative World Stress Test on
//         Baked Rank-15 4x4 km PCG World (0 Lost Writes, 0 Overwrites, 0 Leaks)
// ============================================================================

STRATUM_TEST(collab_world_4_process_concurrent_stress_on_4x4km_pcg_world) {
    NvmeScratchDir work("stress4proc");
    {
        const fs::path world_dir = work.path / "pcg_4x4km_stress";
        const fs::path barrier_dir = work.path / "barrier";
        std::error_code ec;
        fs::create_directories(barrier_dir, ec);

        auto bake_res = bake_fast_4x4km_pcg_world(world_dir, 42020ULL);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_EQ(bake_res->baked_cell_count, 16u);
        STRATUM_EXPECT_TRUE(init_collab_world(world_dir).has_value());

        constexpr uint32_t kNumWorkers = 4u;
        std::vector<StressWorkerSummary> summaries(kNumWorkers);

#if !defined(_WIN32)
        STRATUM_EXPECT_FALSE(g_self_exe_path.empty());
        std::vector<pid_t> pids(kNumWorkers, -1);
        std::vector<fs::path> result_paths(kNumWorkers);
        for (uint32_t w = 0u; w < kNumWorkers; ++w) {
            result_paths[w] = work.path / std::format("worker_{}_result.json", w);
            const pid_t pid = ::fork();
            if (pid == 0) {
                std::string a0 = g_self_exe_path;
                std::string a1 = "--collab-stress-worker";
                std::string a2 = world_dir.string();
                std::string a3 = std::to_string(w);
                std::string a4 = barrier_dir.string();
                std::string a5 = result_paths[w].string();
                char* argv_exec[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data(), nullptr};
                ::execv(g_self_exe_path.c_str(), argv_exec);
                ::_exit(127);
            }
            STRATUM_EXPECT_TRUE(pid > 0);
            pids[w] = pid;
        }

        // Wait (bounded!) until all 4 child OS processes signal readiness, then drop go.flag simultaneously!
        for (uint32_t poll = 0u; poll < 1000u; ++poll) {
            uint32_t ready_n = 0u;
            for (uint32_t w = 0u; w < kNumWorkers; ++w) {
                if (fs::exists(barrier_dir / std::format("ready_{}.flag", w), ec) && !ec) {
                    ++ready_n;
                }
            }
            if (ready_n == kNumWorkers) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        STRATUM_EXPECT_TRUE(write_text_file(barrier_dir / "go.flag", "go\n"));

        for (uint32_t w = 0u; w < kNumWorkers; ++w) {
            int status = 0;
            if (pids[w] > 0) {
                (void)::waitpid(pids[w], &status, 0);
                STRATUM_EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
            }
            auto pj = scene::parse_json(read_text_file(result_paths[w]));
            STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
            if (pj && pj->is_object()) {
                summaries[w].ok = pj->find("ok") && pj->find("ok")->bool_val;
                summaries[w].disjoint_commits = pj->find("disjoint_commits")
                    ? static_cast<uint32_t>(pj->find("disjoint_commits")->number_val) : 0u;
                summaries[w].disjoint_lease_conflicts = pj->find("disjoint_lease_conflicts")
                    ? static_cast<uint32_t>(pj->find("disjoint_lease_conflicts")->number_val) : 99u;
                summaries[w].shared_commits = pj->find("shared_commits")
                    ? static_cast<uint32_t>(pj->find("shared_commits")->number_val) : 0u;
                summaries[w].shared_merge_commits = pj->find("shared_merge_commits")
                    ? static_cast<uint32_t>(pj->find("shared_merge_commits")->number_val) : 0u;
                summaries[w].live_bytes = pj->find("live_bytes")
                    ? static_cast<uint64_t>(pj->find("live_bytes")->number_val) : 999ULL;
            }
        }
#else
        std::vector<std::thread> threads;
        threads.reserve(kNumWorkers);
        for (uint32_t w = 0u; w < kNumWorkers; ++w) {
            threads.emplace_back([&, w]() {
                summaries[w] = run_collab_stress_worker(world_dir, w, barrier_dir);
            });
        }
        for (uint32_t poll = 0u; poll < 1000u; ++poll) {
            uint32_t ready_n = 0u;
            for (uint32_t w = 0u; w < kNumWorkers; ++w) {
                if (fs::exists(barrier_dir / std::format("ready_{}.flag", w), ec) && !ec) ++ready_n;
            }
            if (ready_n == kNumWorkers) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        STRATUM_EXPECT_TRUE(write_text_file(barrier_dir / "go.flag", "go\n"));
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
#endif

        uint32_t total_disjoint = 0u;
        uint32_t total_shared = 0u;
        uint32_t total_merges = 0u;
        for (uint32_t w = 0u; w < kNumWorkers; ++w) {
            STRATUM_EXPECT_TRUE(summaries[w].ok);
            STRATUM_EXPECT_EQ(summaries[w].disjoint_commits, 2u);
            STRATUM_EXPECT_EQ(summaries[w].disjoint_lease_conflicts, 0u);
            STRATUM_EXPECT_EQ(summaries[w].shared_commits, 3u);
            STRATUM_EXPECT_EQ(summaries[w].live_bytes, 0ULL);
            total_disjoint += summaries[w].disjoint_commits;
            total_shared += summaries[w].shared_commits;
            total_merges += summaries[w].shared_merge_commits;
        }
        STRATUM_EXPECT_EQ(total_disjoint, 8u);
        STRATUM_EXPECT_EQ(total_shared, 12u);

        // Verify 100% composed entity integrity across ALL cells touched by all 4 processes!
        // 1. cell_0_0 has all 4 disjoint worker layers (4 * 4 = 16 entities) + own architecture (4) = 20 added entities!
        auto comp_0_0 = compose_cell_scene(world_dir, "cell_0_0");
        STRATUM_EXPECT_TRUE(comp_0_0.has_value());
        if (comp_0_0) {
            STRATUM_EXPECT_EQ(comp_0_0->applied_layers.size(), 5u); // architecture + worker_layer_0..3
            std::unordered_set<std::string> names;
            for (const auto& e : comp_0_0->scene.entities) names.insert(e.name);
            for (uint32_t w = 0u; w < kNumWorkers; ++w) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const std::string en = std::format("W{}_SharedCellProp_{}", w, k);
                    STRATUM_EXPECT_TRUE(names.contains(en));
                    STRATUM_EXPECT_TRUE(comp_0_0->entity_provenance.contains(en));
                    if (comp_0_0->entity_provenance.contains(en)) {
                        STRATUM_EXPECT_EQ(comp_0_0->entity_provenance.at(en).author_id, std::format("author_{}", w));
                    }
                }
            }
        }

        // 2. cell_0_0 .. cell_3_0 each have their worker's 4 own architecture entities
        for (uint32_t w = 0u; w < kNumWorkers; ++w) {
            auto comp_w = compose_cell_scene(world_dir, std::format("cell_{}_0", w));
            STRATUM_EXPECT_TRUE(comp_w.has_value());
            if (comp_w) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const std::string en = std::format("W{}_OwnArch_{}", w, k);
                    STRATUM_EXPECT_TRUE(comp_w->entity_provenance.contains(en));
                    if (comp_w->entity_provenance.contains(en)) {
                        STRATUM_EXPECT_EQ(comp_w->entity_provenance.at(en).author_id, std::format("author_{}", w));
                    }
                }
            }
        }

        // 3. Shared contested cell_1_1 / gameplay_encounters MUST contain ALL 12/12 entities (0 lost writes!)
        auto comp_1_1 = compose_cell_scene(world_dir, "cell_1_1");
        STRATUM_EXPECT_TRUE(comp_1_1.has_value());
        if (comp_1_1) {
            uint32_t found_encounters = 0u;
            for (uint32_t w = 0u; w < kNumWorkers; ++w) {
                for (uint32_t enc = 0u; enc < 3u; ++enc) {
                    const std::string en = std::format("W{}_Enc_{}", w, enc);
                    if (comp_1_1->entity_provenance.contains(en)) {
                        ++found_encounters;
                        STRATUM_EXPECT_EQ(comp_1_1->entity_provenance.at(en).author_id, std::format("author_{}", w));
                        STRATUM_EXPECT_EQ(comp_1_1->entity_provenance.at(en).layer_name, std::string("gameplay_encounters"));
                    }
                }
            }
            STRATUM_EXPECT_EQ(found_encounters, 12u);
        }

        // 4. Verify zero lingering active leases after all 4 workers finished cleanly
        ListLeasesFilter active_only_flt{};
        active_only_flt.active_only = true;
        auto rem_leases = list_leases(world_dir, active_only_flt);
        STRATUM_EXPECT_TRUE(rem_leases.has_value());
        if (rem_leases) STRATUM_EXPECT_EQ(rem_leases->size(), 0u);

        std::printf("[COLLAB-4PROC] workers=4 disjoint_commits=%u (0 lease conflicts) "
                    "shared_commits=%u/12 (3way_merges=%u, 0 lost writes)\n",
                    total_disjoint, total_shared, total_merges);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 5: Rank 10 .stlayer Dependency Graph + Incremental Cook, Strict Codec
//         Negative/UBSan/uint64/Symlink Gates, 4 MCP Tools & CLI `stratum collab`
// ============================================================================

STRATUM_TEST(collab_world_cook_strict_codecs_mcp_and_cli_gates) {
    NvmeScratchDir work("cook_mcp_cli");
    {
        const fs::path world_dir = work.path / "collab_cook_world";
        auto bake_res = bake_fast_4x4km_pcg_world(world_dir, 42021ULL);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_TRUE(init_collab_world(world_dir).has_value());

        // --- A. Strict .stlayer & .stlease codec round-trip (uint64 >= 100000) & negative/UBSan/traversal gates ---
        {
            CollabLayerDocument ldoc{};
            ldoc.cell_id = "cell_0_0";
            ldoc.layer_name = "architecture";
            ldoc.layer_priority = 100;
            ldoc.active = true;
            ldoc.base_cell_path = "cells/cell_0_0.stscene";
            ldoc.author_id = "alice";
            ldoc.session_id = "s_u64";
            ldoc.updated_epoch_ms = 1735640313987ULL; // >= 100000, must NEVER emit scientific notation!
            ldoc.scene.name = "u64_test";
            ldoc.scene.entities.push_back(make_box_entity("BigTimeEnt", Float3{1.0f, 2.0f, 3.0f}));
            ldoc.revision = compute_collab_layer_revision(ldoc);
            EntityProvenance ep{};
            ep.entity_name = "BigTimeEnt";
            ep.author_id = "alice";
            ep.layer_name = "architecture";
            ep.cell_id = "cell_0_0";
            ep.revision = ldoc.revision;
            ep.updated_epoch_ms = 18446744073709551615ULL; // UINT64_MAX exact decimal!
            ldoc.provenance.push_back(ep);

            const std::string txt = serialize_stlayer_json(ldoc, 2);
            STRATUM_EXPECT_TRUE(txt.find("1735640313987") != std::string::npos);
            STRATUM_EXPECT_TRUE(txt.find("18446744073709551615") != std::string::npos);
            STRATUM_EXPECT_TRUE(txt.find("1.735") == std::string::npos);
            STRATUM_EXPECT_TRUE(txt.find("e+") == std::string::npos);
            auto reparsed = parse_stlayer_json(txt);
            STRATUM_EXPECT_TRUE(reparsed.has_value());
            if (reparsed) {
                STRATUM_EXPECT_EQ(reparsed->updated_epoch_ms, 1735640313987ULL);
                STRATUM_EXPECT_EQ(reparsed->provenance.size(), 1u);
                if (!reparsed->provenance.empty()) {
                    STRATUM_EXPECT_EQ(reparsed->provenance[0].updated_epoch_ms, 18446744073709551615ULL);
                }
            }

            // .stlease exact decimal uint64 round-trip
            CollabLease lobj{};
            lobj.lease_id = "lease-1-1-abcdef0123456789";
            lobj.scope = LeaseScope::CellLayer;
            lobj.cell_id = "cell_0_0";
            lobj.layer_name = "architecture";
            lobj.author_id = "alice";
            lobj.session_id = "s1";
            lobj.holder_pid = 123456ULL;
            lobj.holder_host = "workstation";
            lobj.acquired_epoch_ms = 1735640313000ULL;
            lobj.renewed_epoch_ms = 1735640313500ULL;
            lobj.expires_epoch_ms = 1735640613500ULL;
            lobj.ttl_ms = 300000ULL;
            const std::string ltxt = serialize_stlease_json(lobj, 2);
            STRATUM_EXPECT_TRUE(ltxt.find("1735640313000") != std::string::npos);
            STRATUM_EXPECT_TRUE(ltxt.find("300000") != std::string::npos);
            STRATUM_EXPECT_TRUE(ltxt.find("e+") == std::string::npos);
            auto lrep = parse_stlease_json(ltxt);
            STRATUM_EXPECT_TRUE(lrep.has_value());
            if (lrep) STRATUM_EXPECT_EQ(lrep->acquired_epoch_ms, 1735640313000ULL);

            // Negative codec rejections: duplicate keys, unknown keys, 1e100 float overflow, 1e20 int sci-notation, NaN, path traversal
            STRATUM_EXPECT_FALSE(parse_stlayer_json(R"({"schema_version":1,"schema_version":1})").has_value());
            STRATUM_EXPECT_FALSE(parse_stlayer_json(R"({"schema_version":1,"evil_unknown_key":true})").has_value());
            STRATUM_EXPECT_FALSE(parse_stlease_json(
                R"({"schema_version":1,"lease_id":"l1","scope":"cell_layer","cell_id":"cell_0_0","layer_name":"arch","entity_name":"","author_id":"a","session_id":"s","holder_pid":1,"holder_host":"h","acquired_epoch_ms":1e20,"renewed_epoch_ms":1,"expires_epoch_ms":2,"ttl_ms":1000,"hold_kernel_lock":true})").has_value());
            STRATUM_EXPECT_FALSE(parse_stlayer_json(
                std::format(R"({{"schema_version":1,"cell_id":"cell_0_0","layer_name":"arch","layer_priority":100,"active":true,"override_settings":false,"base_cell_path":"cells/cell_0_0.stscene","author_id":"alice","session_id":"s","updated_epoch_ms":100000,"revision":"{}","removed_entities":[],"scene":{{"version":2,"name":"bad","entities":[{{"name":"X","pos":[1e100,0,0]}}]}},"provenance":[]}})",
                            ldoc.revision)).has_value());
            STRATUM_EXPECT_FALSE(parse_stlayer_json(
                std::format(R"({{"schema_version":1,"cell_id":"../escape","layer_name":"arch","layer_priority":100,"active":true,"override_settings":false,"base_cell_path":"cells/cell_0_0.stscene","author_id":"alice","session_id":"s","updated_epoch_ms":100000,"revision":"{}","removed_entities":[],"scene":{{"version":2,"name":"bad","entities":[]}},"provenance":[]}})",
                            ldoc.revision)).has_value());
            STRATUM_EXPECT_FALSE(parse_stlayer_json(
                std::format(R"({{"schema_version":1,"cell_id":"cell_0_0","layer_name":"arch","layer_priority":100,"active":true,"override_settings":false,"base_cell_path":"/etc/passwd","author_id":"alice","session_id":"s","updated_epoch_ms":100000,"revision":"{}","removed_entities":[],"scene":{{"version":2,"name":"bad","entities":[]}},"provenance":[]}})",
                            ldoc.revision)).has_value());

            // Safe segment rejections
            STRATUM_EXPECT_FALSE(is_valid_collab_segment(".."));
            STRATUM_EXPECT_FALSE(is_valid_collab_segment("a/b"));
            STRATUM_EXPECT_FALSE(is_valid_collab_segment("a\\b"));
            STRATUM_EXPECT_FALSE(is_valid_collab_segment("C:evil"));
            STRATUM_EXPECT_FALSE(is_valid_collab_segment(std::string("bad\x01name", 8)));
        }

        // --- B. Rank 10 .stlayer Dependency Graph + Incremental Cook Verification ---
        {
            // Write a real custom .obj mesh + .ppm texture referenced from a .stlayer
            const fs::path obj_path = world_dir / "assets" / "watchtower.obj";
            const fs::path ppm_path = world_dir / "assets" / "watchtower.ppm";
            STRATUM_EXPECT_TRUE(write_text_file(
                obj_path,
                "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1/1 2/2/1 3/3/1\n"));
            STRATUM_EXPECT_TRUE(write_text_file(
                ppm_path, "P3\n2 2\n255\n200 120 60 200 120 60 200 120 60 200 120 60\n"));

            scene::SceneEntity wt = make_box_entity("CustomWatchtower", Float3{-1510.0f, 32.0f, -1510.0f});
            wt.mesh = "../../assets/watchtower.obj";
            wt.material->albedo_tex = "../../assets/watchtower.ppm";

            CommitLayerRequest creq{};
            creq.cell_id = "cell_0_0";
            creq.layer_name = "architecture";
            creq.author_id = "alice";
            creq.condition = scene::SceneWriteCondition::must_be_absent();
            creq.scene.name = "cell_0_0_arch";
            creq.scene.entities.push_back(wt);
            auto cr = commit_layer(world_dir, creq);
            STRATUM_EXPECT_TRUE(cr.has_value());
            if (!cr) return;

            assets::DependencyGraphBuildOptions gopts{};
            gopts.project_root = world_dir;
            gopts.root_assets = {world_dir / "world.stworld"};
            gopts.scan_project_for_orphans = true;
            auto gres = assets::AssetDependencyGraph::build(gopts);
            STRATUM_EXPECT_TRUE(gres.has_value());
            if (gres) {
                STRATUM_EXPECT_FALSE(gres->diagnostics().has_missing_dependencies());
                STRATUM_EXPECT_FALSE(gres->diagnostics().has_cycles());
                const auto* lnode = gres->find_node("layers/cell_0_0/architecture.stlayer");
                STRATUM_EXPECT_TRUE(lnode != nullptr);
                if (lnode) {
                    STRATUM_EXPECT_EQ(lnode->type, assets::AssetType::WorldLayer);
                    STRATUM_EXPECT_TRUE(lnode->reachable_from_roots);
                }
                STRATUM_EXPECT_TRUE(gres->find_node("assets/watchtower.obj") != nullptr);
                STRATUM_EXPECT_TRUE(gres->find_node("assets/watchtower.ppm") != nullptr);
            }

            // Cold cook -> warm 100% cache hit -> mutate texture -> incremental re-cook of ONLY affected chain!
            assets::IncrementalCookConfig ccfg{};
            ccfg.project_root = world_dir;
            ccfg.root_scenes = {world_dir / "world.stworld"};
            ccfg.out_dir = work.path / "cooked_out";
            ccfg.cache_dir = work.path / "cooked_cache";
            ccfg.strict = true;

            auto c1 = assets::cook_incremental(ccfg);
            STRATUM_EXPECT_TRUE(c1.has_value() && c1->ok);
            if (c1) {
                STRATUM_EXPECT_TRUE(c1->by_uri.contains("layers/cell_0_0/architecture.stlayer"));
                STRATUM_EXPECT_TRUE(c1->by_uri.contains("assets/watchtower.obj"));
                STRATUM_EXPECT_TRUE(c1->by_uri.contains("assets/watchtower.ppm"));
            }

            auto c2 = assets::cook_incremental(ccfg);
            STRATUM_EXPECT_TRUE(c2.has_value() && c2->ok);
            if (c2) {
                STRATUM_EXPECT_EQ(c2->stats.cooked_count, 0u);
                STRATUM_EXPECT_EQ(c2->stats.cache_hits, c2->stats.total_assets);
            }

            // Mutate texture -> only watchtower.ppm + architecture.stlayer + world.stworld recook!
            STRATUM_EXPECT_TRUE(write_text_file(
                ppm_path, "P3\n2 2\n255\n60 180 240 60 180 240 60 180 240 60 180 240\n"));
            auto c3 = assets::cook_incremental(ccfg);
            STRATUM_EXPECT_TRUE(c3.has_value() && c3->ok);
            if (c3) {
                STRATUM_EXPECT_EQ(c3->stats.cooked_count, 3u); // ppm + stlayer + stworld
                STRATUM_EXPECT_TRUE(c3->stats.cache_hits > 10u);
            }
        }

#if !defined(_WIN32)
        // Symlink escape refusal inside layers/<cell>/
        {
            const fs::path outside = work.path / "outside.stlayer";
            STRATUM_EXPECT_TRUE(write_text_file(outside, "{}\n"));
            const fs::path sym = world_dir / "layers" / "cell_0_0" / "evil_link.stlayer";
            std::error_code sec;
            fs::create_symlink(outside, sym, sec);
            if (!sec) {
                auto comp_bad = compose_cell_scene(world_dir, "cell_0_0");
                STRATUM_EXPECT_FALSE(comp_bad.has_value());
                fs::remove(sym, sec);
            }
        }
#endif

        // --- C. All 4 Built-In MCP `world.*` Tools (Positive + Strict Negative Validation) ---
        {
            const auto defs = mcp::AuthoringSession::tool_definitions();
            STRATUM_EXPECT_EQ(defs.size(), 43u);
            for (const char* tname : {
                     "world.lease_acquire", "world.lease_release",
                     "world.lease_status", "world.layer_commit"}) {
                STRATUM_EXPECT_TRUE(mcp::AuthoringSession::is_known_tool(tname));
            }

            mcp::AuthoringSession sess;
            mcp::AuthoringSessionConfig scfg{};
            scfg.project_dir = world_dir;
            scfg.headless = true;
            STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

            // Acquire CellLayer lease via MCP
            auto m_acq = sess.call_tool("world.lease_acquire", *scene::parse_json(R"({
                "scope": "cell_layer",
                "cell_id": "cell_0_2",
                "layer_name": "lighting",
                "author_id": "mcp_alice",
                "session_id": "mcp_s1",
                "ttl_ms": 60000
            })"));
            STRATUM_EXPECT_TRUE(m_acq.has_value());
            std::string mcp_lease_id;
            if (m_acq) {
                const auto* lj = m_acq->find("lease");
                STRATUM_EXPECT_TRUE(lj && lj->find("lease_id"));
                if (lj && lj->find("lease_id")) mcp_lease_id = lj->find("lease_id")->string_val;
            }
            STRATUM_EXPECT_FALSE(mcp_lease_id.empty());

            // Overlapping acquire returns Conflict
            auto m_conf = sess.call_tool("world.lease_acquire", *scene::parse_json(R"({
                "scope": "entity",
                "cell_id": "cell_0_2",
                "layer_name": "lighting",
                "entity_name": "Lamp_1",
                "author_id": "mcp_bob",
                "ttl_ms": 60000
            })"));
            STRATUM_EXPECT_FALSE(m_conf.has_value());
            STRATUM_EXPECT_EQ(m_conf.error().code, ErrorCode::Conflict);

            // Inspect lease status via MCP
            auto m_st = sess.call_tool("world.lease_status", *scene::parse_json(R"({
                "cell_id": "cell_0_2",
                "active_only": true,
                "include_layers": true
            })"));
            STRATUM_EXPECT_TRUE(m_st.has_value());
            if (m_st) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(m_st->find("active_lease_count")->number_val), 1ULL);
            }

            // Commit layer via MCP with inline scene JSON object
            scene::JsonValue commit_args = scene::JsonValue::make_object();
            commit_args.set("cell_id", "cell_0_2");
            commit_args.set("layer_name", "lighting");
            commit_args.set("author_id", "mcp_alice");
            commit_args.set("lease_id", mcp_lease_id);
            commit_args.set("policy", "fail");
            scene::SceneDocument mcp_sdoc{};
            mcp_sdoc.name = "cell_0_2_lighting";
            mcp_sdoc.entities.push_back(make_box_entity("McpBeacon", Float3{-1500.0f, 35.0f, 500.0f}));
            commit_args.set("scene", scene::scene_to_json(mcp_sdoc));
            auto m_com = sess.call_tool("world.layer_commit", commit_args);
            STRATUM_EXPECT_TRUE(m_com.has_value());
            if (m_com) {
                STRATUM_EXPECT_TRUE(m_com->find("committed") && m_com->find("committed")->bool_val);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(m_com->find("entity_count")->number_val), 1ULL);
            }

            // Release lease via MCP
            scene::JsonValue rel_args = scene::JsonValue::make_object();
            rel_args.set("lease_id", mcp_lease_id);
            rel_args.set("author_id", "mcp_alice");
            rel_args.set("cell_id", "cell_0_2");
            auto m_rel = sess.call_tool("world.lease_release", rel_args);
            STRATUM_EXPECT_TRUE(m_rel.has_value());

            // Strict negative MCP validations (zero silent clamping, reject traversal & bad types)
            STRATUM_EXPECT_FALSE(sess.call_tool("world.lease_acquire", *scene::parse_json(
                R"({"scope":"cell_layer","cell_id":"cell_0_2","layer_name":"lighting","author_id":"a","ttl_ms":10})")).has_value());
            STRATUM_EXPECT_FALSE(sess.call_tool("world.lease_acquire", *scene::parse_json(
                R"({"scope":"cell_layer","cell_id":"cell_0_2","layer_name":"lighting","author_id":"a","ttl_ms":999999999})")).has_value());
            STRATUM_EXPECT_FALSE(sess.call_tool("world.lease_acquire", *scene::parse_json(
                R"({"scope":"bogus","cell_id":"cell_0_2","layer_name":"lighting","author_id":"a"})")).has_value());
            STRATUM_EXPECT_FALSE(sess.call_tool("world.lease_acquire", *scene::parse_json(
                R"({"world_dir":"../escape","scope":"cell_layer","cell_id":"cell_0_2","layer_name":"lighting","author_id":"a"})")).has_value());
            STRATUM_EXPECT_FALSE(sess.call_tool("world.layer_commit", *scene::parse_json(
                R"({"cell_id":"cell_0_2","layer_name":"lighting","author_id":"a","layer_priority":9999999})")).has_value());
            STRATUM_EXPECT_FALSE(sess.call_tool("world.layer_commit", *scene::parse_json(
                R"({"cell_id":"cell_0_2","layer_name":"lighting","author_id":"a","scene_path":"a.stscene","scene_dsl":"scene \"X\" {}"})")).has_value());

            sess.shutdown();
        }

        // --- D. CLI `stratum collab --json` Positive & Negative Gates ---
        {
            const fs::path cli_bin = fs::path(STRATUM_CLI_PATH);
            STRATUM_EXPECT_TRUE(fs::exists(cli_bin));

            auto run_cli = [&](const std::vector<std::string>& args, std::string& out_str) -> int {
                auto r = core::os_run_process(cli_bin, args, &out_str);
                return r ? *r : -1;
            };

            // 1. init
            std::string out;
            STRATUM_EXPECT_EQ(run_cli({"collab", "--world", world_dir.string(), "--op", "init", "--json"}, out), 0);
            auto j_init = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_init.has_value() && j_init->find("ok") && j_init->find("ok")->bool_val);

            // 2. acquire-lease
            out.clear();
            STRATUM_EXPECT_EQ(run_cli({
                "collab", "--world", world_dir.string(), "--op", "acquire-lease",
                "--author", "cli_alice", "--session", "cli_s1",
                "--cell", "cell_3_3", "--layer", "vfx_dressing", "--ttl-ms", "60000", "--json"}, out), 0);
            auto j_acq = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_acq.has_value() && j_acq->find("ok") && j_acq->find("ok")->bool_val);
            std::string cli_lease_id;
            if (j_acq && j_acq->find("lease") && j_acq->find("lease")->find("lease_id")) {
                cli_lease_id = j_acq->find("lease")->find("lease_id")->string_val;
            }
            STRATUM_EXPECT_FALSE(cli_lease_id.empty());

            // 3. Conflicting acquire-lease -> non-zero exit + structured JSON error!
            out.clear();
            STRATUM_EXPECT_NE(run_cli({
                "collab", "--world", world_dir.string(), "--op", "acquire-lease",
                "--author", "cli_bob", "--cell", "cell_3_3", "--layer", "vfx_dressing", "--json"}, out), 0);
            auto j_cf = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_cf.has_value() && j_cf->find("ok") && !j_cf->find("ok")->bool_val);
            if (j_cf) {
                STRATUM_EXPECT_EQ(j_cf->find("error_code")->string_val, std::string("conflict"));
                STRATUM_EXPECT_TRUE(j_cf->find("conflict") != nullptr);
            }

            // 4. list-leases + renew-lease
            out.clear();
            STRATUM_EXPECT_EQ(run_cli({
                "collab", "--world", world_dir.string(), "--op", "list-leases",
                "--cell", "cell_3_3", "--active-only", "--json"}, out), 0);
            auto j_list = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_list.has_value() && j_list->find("ok") && j_list->find("ok")->bool_val);
            if (j_list) STRATUM_EXPECT_EQ(static_cast<uint64_t>(j_list->find("active_lease_count")->number_val), 1ULL);

            out.clear();
            STRATUM_EXPECT_EQ(run_cli({
                "collab", "--world", world_dir.string(), "--op", "renew-lease",
                "--author", "cli_alice", "--cell", "cell_3_3",
                "--lease-id", cli_lease_id, "--ttl-ms", "90000", "--json"}, out), 0);
            auto j_ren = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_ren.has_value() && j_ren->find("ok") && j_ren->find("ok")->bool_val);

            // 5. commit-layer + merge-check + compose-cell --out + release-lease
            const fs::path layer_scene_file = work.path / "cli_vfx_layer.stscene";
            scene::SceneDocument cli_doc{};
            cli_doc.name = "cell_3_3_vfx";
            cli_doc.entities.push_back(make_box_entity("CliCampfire", Float3{1500.0f, 20.0f, 1500.0f}));
            STRATUM_EXPECT_TRUE(scene::save_stscene(layer_scene_file, cli_doc).has_value());

            out.clear();
            STRATUM_EXPECT_EQ(run_cli({
                "collab", "--world", world_dir.string(), "--op", "commit-layer",
                "--author", "cli_alice", "--cell", "cell_3_3", "--layer", "vfx_dressing",
                "--lease-id", cli_lease_id, "--scene-file", layer_scene_file.string(),
                "--policy", "fail", "--json"}, out), 0);
            auto j_com = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_com.has_value() && j_com->find("ok") && j_com->find("ok")->bool_val);
            std::string cli_rev;
            if (j_com && j_com->find("revision")) cli_rev = j_com->find("revision")->string_val;
            STRATUM_EXPECT_TRUE(cli_rev.starts_with("sha256:"));

            out.clear();
            STRATUM_EXPECT_EQ(run_cli({
                "collab", "--world", world_dir.string(), "--op", "merge-check",
                "--author", "cli_alice", "--cell", "cell_3_3", "--layer", "vfx_dressing",
                "--scene-file", layer_scene_file.string(), "--base-revision", cli_rev, "--json"}, out), 0);
            auto j_mc = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_mc.has_value() && j_mc->find("clean") && j_mc->find("clean")->bool_val);

            const fs::path composed_out = work.path / "cell_3_3_composed.stscene";
            out.clear();
            STRATUM_EXPECT_EQ(run_cli({
                "collab", "--world", world_dir.string(), "--op", "compose-cell",
                "--cell", "cell_3_3", "--out", composed_out.string(), "--json"}, out), 0);
            auto j_cmp = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_cmp.has_value() && j_cmp->find("ok") && j_cmp->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(fs::exists(composed_out));

            out.clear();
            STRATUM_EXPECT_EQ(run_cli({
                "collab", "--world", world_dir.string(), "--op", "release-lease",
                "--author", "cli_alice", "--cell", "cell_3_3", "--lease-id", cli_lease_id, "--json"}, out), 0);
            auto j_rel = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_rel.has_value() && j_rel->find("released") && j_rel->find("released")->bool_val);

            // 6. Negative CLI args -> non-zero + pure JSON error
            out.clear();
            STRATUM_EXPECT_NE(run_cli({
                "collab", "--world", world_dir.string(), "--op", "acquire-lease",
                "--ttl-ms", "5", "--json"}, out), 0);
            auto j_bad = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(j_bad.has_value() && j_bad->find("ok") && !j_bad->find("ok")->bool_val);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 6: Adversarial Security & Lease Invariants Regression Suite
//   1. Wrong cell_id hint release_lease non-eviction of live kernel lock
//   2. Entity-lease omission/deletion bypass prevention & session_id exclusivity
//   3. Cross-process renew_lease kernel-lock inode protection & recycled-PID
//      expired lease reclamation
//   4. .stratum_revisions / .stratum_leases / trailing-slash symlink refusal,
//      trailing-dot segment rejection, exact-decimal ttl_ms JSON, and MCP
//      backslash / UNC / drive-relative / NTFS-ADS / symlink path rejection
// ============================================================================

STRATUM_TEST(collab_world_adversarial_security_and_lease_invariants) {
    NvmeScratchDir work("adv_sec");
    {
        const fs::path world_dir = work.path / "sec_world";
        auto bake_res = bake_fast_4x4km_pcg_world(world_dir, 42026ULL);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_TRUE(init_collab_world(world_dir).has_value());

        auto make_cl = [](std::string cell, std::string layer, std::string author,
                          std::string sess, uint64_t ttl = 60000ULL, bool klock = true) {
            AcquireLeaseRequest r{};
            r.scope = LeaseScope::CellLayer;
            r.cell_id = std::move(cell);
            r.layer_name = std::move(layer);
            r.author_id = std::move(author);
            r.session_id = std::move(sess);
            r.ttl_ms = ttl;
            r.hold_kernel_lock = klock;
            return r;
        };
        auto make_en = [](std::string cell, std::string layer, std::string entity,
                          std::string author, std::string sess, uint64_t ttl = 60000ULL) {
            AcquireLeaseRequest r{};
            r.scope = LeaseScope::Entity;
            r.cell_id = std::move(cell);
            r.layer_name = std::move(layer);
            r.entity_name = std::move(entity);
            r.author_id = std::move(author);
            r.session_id = std::move(sess);
            r.ttl_ms = ttl;
            r.hold_kernel_lock = true;
            return r;
        };

        // --- 1. Wrong cell_id hint release_lease MUST NOT evict Alice's live kernel-locked fd ---
        {
            auto alice_l = acquire_lease(world_dir, make_cl("cell_0_0", "architecture", "alice", "s_a1", 120ULL, true));
            STRATUM_EXPECT_TRUE(alice_l.has_value());
            if (!alice_l) return;

            // Mallory supplies wrong cell_id hint -> NotFound, MUST NOT evict Alice's in-process handle!
            auto mal_wrong_cell = release_lease(world_dir, {alice_l->lease_id, "mallory", "cell_9_9"});
            STRATUM_EXPECT_FALSE(mal_wrong_cell.has_value());
            STRATUM_EXPECT_EQ(mal_wrong_cell.error().code, ErrorCode::NotFound);

            // Even Alice with wrong cell_id hint -> NotFound, MUST NOT evict her live handle in cell_0_0!
            auto alice_wrong_cell = release_lease(world_dir, {alice_l->lease_id, "alice", "cell_9_9"});
            STRATUM_EXPECT_FALSE(alice_wrong_cell.has_value());
            STRATUM_EXPECT_EQ(alice_wrong_cell.error().code, ErrorCode::NotFound);

            // Mallory with empty cell_id hint -> Conflict, MUST NOT evict Alice's live handle!
            auto mal_no_cell = release_lease(world_dir, {alice_l->lease_id, "mallory", ""});
            STRATUM_EXPECT_FALSE(mal_no_cell.has_value());
            STRATUM_EXPECT_EQ(mal_no_cell.error().code, ErrorCode::Conflict);

            // Wait past 120ms TTL: Alice's live kernel flock MUST still prevent theft!
            std::this_thread::sleep_for(std::chrono::milliseconds(180));
            LeaseConflictInfo cf{};
            auto steal = acquire_lease(world_dir, make_cl("cell_0_0", "architecture", "mallory", "s_m1"), &cf);
            STRATUM_EXPECT_FALSE(steal.has_value());
            STRATUM_EXPECT_EQ(steal.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_EQ(cf.holder_author_id, std::string("alice"));

            STRATUM_EXPECT_TRUE(release_lease(world_dir, {alice_l->lease_id, "alice", "cell_0_0"}).has_value());
        }

        // --- 2. Entity-lease deletion/omission bypass prevention & session_id exclusivity ---
        {
            scene::SceneDocument seed{};
            seed.name = "cell_0_0_arch";
            seed.entities.push_back(make_box_entity("TowerA", Float3{-1500.0f, 10.0f, -1500.0f}));
            seed.entities.push_back(make_box_entity("TowerB", Float3{-1480.0f, 10.0f, -1500.0f}));
            CommitLayerRequest sreq{};
            sreq.cell_id = "cell_0_0";
            sreq.layer_name = "architecture";
            sreq.author_id = "seed_author";
            sreq.condition = scene::SceneWriteCondition::must_be_absent();
            sreq.scene = seed;
            auto sres = commit_layer(world_dir, sreq);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (!sres) return;

            // Carol acquires an exclusive Entity lease on TowerA
            auto carol_l = acquire_lease(world_dir, make_en("cell_0_0", "architecture", "TowerA", "carol", "carol_s1"));
            STRATUM_EXPECT_TRUE(carol_l.has_value());
            if (!carol_l) return;

            // Mallory tries to omit TowerA (keeping only TowerB) under ExpectedRevision AND ForceReplace -> BOTH MUST FAIL!
            scene::SceneDocument omit_tower_a{};
            omit_tower_a.name = "cell_0_0_arch";
            omit_tower_a.entities.push_back(make_box_entity("TowerB", Float3{-1475.0f, 10.0f, -1500.0f}));

            CommitLayerRequest mal_cas{};
            mal_cas.cell_id = "cell_0_0";
            mal_cas.layer_name = "architecture";
            mal_cas.author_id = "mallory";
            mal_cas.session_id = "mal_s1";
            mal_cas.condition = scene::SceneWriteCondition::expected(sres->layer.revision);
            mal_cas.policy = CollabCommitPolicy::FailOnConflict;
            mal_cas.scene = omit_tower_a;
            CommitConflictInfo mcf{};
            auto mal_cas_res = commit_layer(world_dir, mal_cas, &mcf);
            STRATUM_EXPECT_FALSE(mal_cas_res.has_value());
            STRATUM_EXPECT_EQ(mal_cas_res.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_TRUE(mcf.is_lease_conflict);
            if (mcf.lease_conflict) {
                STRATUM_EXPECT_EQ(mcf.lease_conflict->holder_author_id, std::string("carol"));
            }

            CommitLayerRequest mal_force = mal_cas;
            mal_force.condition = scene::SceneWriteCondition::force_replace();
            mal_force.policy = CollabCommitPolicy::ForceReplace;
            CommitConflictInfo mcf2{};
            auto mal_force_res = commit_layer(world_dir, mal_force, &mcf2);
            STRATUM_EXPECT_FALSE(mal_force_res.has_value());
            STRATUM_EXPECT_EQ(mal_force_res.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_TRUE(mcf2.is_lease_conflict);

            // Verify TowerA is still intact on disk
            auto still_on_disk = load_stlayer(sres->layer_abs_path);
            STRATUM_EXPECT_TRUE(still_on_disk.has_value());
            if (still_on_disk) {
                bool found_tower_a = false;
                for (const auto& e : still_on_disk->scene.entities) {
                    if (e.name == "TowerA") found_tower_a = true;
                }
                STRATUM_EXPECT_TRUE(found_tower_a);
            }

            // Mallory CAN commit when TowerA is preserved unchanged and only TowerB is modified!
            scene::SceneDocument keep_a_edit_b = seed;
            keep_a_edit_b.entities[1].pos = Float3{-1470.0f, 10.0f, -1500.0f};
            CommitLayerRequest ok_b = mal_cas;
            ok_b.scene = keep_a_edit_b;
            auto ok_b_res = commit_layer(world_dir, ok_b);
            STRATUM_EXPECT_TRUE(ok_b_res.has_value());

            STRATUM_EXPECT_TRUE(release_lease(world_dir, {carol_l->lease_id, "carol", "cell_0_0"}).has_value());

            // Same-author session_id exclusivity in commit_layer
            auto alice_s1_l = acquire_lease(world_dir, make_cl("cell_0_0", "lighting", "alice", "alice_s1"));
            STRATUM_EXPECT_TRUE(alice_s1_l.has_value());
            if (!alice_s1_l) return;

            CommitLayerRequest other_sess{};
            other_sess.cell_id = "cell_0_0";
            other_sess.layer_name = "lighting";
            other_sess.author_id = "alice";
            other_sess.session_id = "alice_s2";
            other_sess.condition = scene::SceneWriteCondition::must_be_absent();
            other_sess.scene.name = "cell_0_0_lighting";
            other_sess.scene.entities.push_back(make_box_entity("Lamp_S2", Float3{0.0f, 5.0f, 0.0f}));

            // Without lease_id -> Conflict
            CommitConflictInfo scf1{};
            auto os1 = commit_layer(world_dir, other_sess, &scf1);
            STRATUM_EXPECT_FALSE(os1.has_value());
            STRATUM_EXPECT_EQ(os1.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_TRUE(scf1.is_lease_conflict);

            // With lease_id but mismatched session_id -> Conflict
            other_sess.lease_id = alice_s1_l->lease_id;
            CommitConflictInfo scf2{};
            auto os2 = commit_layer(world_dir, other_sess, &scf2);
            STRATUM_EXPECT_FALSE(os2.has_value());
            STRATUM_EXPECT_EQ(os2.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_TRUE(scf2.is_lease_conflict);

            // Matching session_id + lease_id -> succeeds cleanly!
            other_sess.session_id = "alice_s1";
            auto os3 = commit_layer(world_dir, other_sess);
            STRATUM_EXPECT_TRUE(os3.has_value());

            STRATUM_EXPECT_TRUE(release_lease(world_dir, {alice_s1_l->lease_id, "alice", "cell_0_0"}).has_value());
        }

        // --- 3. Cross-process renew_lease kernel-lock protection & recycled-PID reclamation ---
        {
#if !defined(_WIN32)
            if (!g_self_exe_path.empty()) {
                const fs::path ready_flag = work.path / "ren_child_ready.flag";
                const fs::path stop_flag = work.path / "ren_child_stop.flag";
                const pid_t cpid = ::fork();
                if (cpid == 0) {
                    std::string a0 = g_self_exe_path;
                    std::string a1 = "--collab-live-lease-child";
                    std::string a2 = world_dir.string();
                    std::string a3 = ready_flag.string();
                    std::string a4 = stop_flag.string();
                    std::string a5 = "120";
                    char* argv_exec[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data(), nullptr};
                    ::execv(g_self_exe_path.c_str(), argv_exec);
                    ::_exit(127);
                }
                STRATUM_EXPECT_TRUE(cpid > 0);
                if (cpid > 0) {
                    for (uint32_t w = 0u; w < 500u; ++w) {
                        std::error_code ec;
                        if (fs::exists(ready_flag, ec) && !ec) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    STRATUM_EXPECT_TRUE(fs::exists(ready_flag));

                    ListLeasesFilter lf{};
                    lf.cell_id = "cell_0_0";
                    lf.layer_name = "live_guard_layer";
                    lf.active_only = true;
                    auto found = list_leases(world_dir, lf);
                    STRATUM_EXPECT_TRUE(found.has_value() && found->size() == 1u);
                    if (found && !found->empty()) {
                        // Peer process MUST NOT renew child's kernel-locked lease (would replace inode & orphan flock!)
                        auto xproc_ren = renew_lease(world_dir, RenewLeaseRequest{
                            (*found)[0].lease_id, "live_child_author", "cell_0_0", 60000ULL});
                        STRATUM_EXPECT_FALSE(xproc_ren.has_value());
                        STRATUM_EXPECT_EQ(xproc_ren.error().code, ErrorCode::Conflict);
                    }

                    // Sleep past 120ms TTL and verify child's original flock STILL protects the lease!
                    std::this_thread::sleep_for(std::chrono::milliseconds(180));
                    LeaseConflictInfo ccf{};
                    auto steal = acquire_lease(world_dir, make_cl("cell_0_0", "live_guard_layer", "thief", "ts1"), &ccf);
                    STRATUM_EXPECT_FALSE(steal.has_value());
                    STRATUM_EXPECT_EQ(steal.error().code, ErrorCode::Conflict);
                    STRATUM_EXPECT_EQ(ccf.holder_author_id, std::string("live_child_author"));

                    STRATUM_EXPECT_TRUE(write_text_file(stop_flag, "stop\n"));
                    int status = 0;
                    (void)::waitpid(cpid, &status, 0);
                    STRATUM_EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);

                    auto reclaimed = acquire_lease(world_dir, make_cl("cell_0_0", "live_guard_layer", "reclaimer", "rs1"));
                    STRATUM_EXPECT_TRUE(reclaimed.has_value());
                    if (reclaimed) {
                        STRATUM_EXPECT_TRUE(release_lease(world_dir, {reclaimed->lease_id, "reclaimer", "cell_0_0"}).has_value());
                    }
                }
            }
#endif
            // Expired local lease whose holder_pid matches a LIVE PID (simulating OS PID reuse after crash)
            // with NO held kernel lock MUST cleanly reclaim!
            CollabLease recycled_pid{};
            recycled_pid.lease_id = "lease-recycled-pid-0000000000000002";
            recycled_pid.scope = LeaseScope::CellLayer;
            recycled_pid.cell_id = "cell_2_3";
            recycled_pid.layer_name = "audio_zones";
            recycled_pid.author_id = "crashed_recycled_user";
            recycled_pid.session_id = "crashed_s";
            recycled_pid.holder_pid = core::os_pid(); // LIVE current process PID, but NO open flock!
            recycled_pid.holder_host = core::os_hostname();
            const uint64_t now_ms = collab_now_epoch_ms();
            recycled_pid.acquired_epoch_ms = (now_ms > 20000ULL) ? (now_ms - 20000ULL) : 1000ULL;
            recycled_pid.renewed_epoch_ms = recycled_pid.acquired_epoch_ms;
            recycled_pid.expires_epoch_ms = (now_ms > 5000ULL) ? (now_ms - 5000ULL) : 2000ULL;
            recycled_pid.ttl_ms = 1000ULL;
            recycled_pid.hold_kernel_lock = true;

            const fs::path recycled_file = world_dir / ".stratum_leases" / "stale_recycled_pid.lease";
            STRATUM_EXPECT_TRUE(write_text_file(recycled_file, serialize_stlease_json(recycled_pid, 2) + "\n"));

            auto rec_res = acquire_lease(world_dir, make_cl("cell_2_3", "audio_zones", "fresh_owner", "fs1"));
            STRATUM_EXPECT_TRUE(rec_res.has_value());
            if (rec_res) {
                STRATUM_EXPECT_EQ(rec_res->author_id, std::string("fresh_owner"));
                STRATUM_EXPECT_TRUE(release_lease(world_dir, {rec_res->lease_id, "fresh_owner", "cell_2_3"}).has_value());
            }
        }

        // --- 4. Trailing dot rejection, ttl_ms exact decimal JSON, symlink escapes, & MCP path hardening ---
        {
            STRATUM_EXPECT_FALSE(is_valid_collab_segment("cell_0_0."));
            STRATUM_EXPECT_FALSE(is_valid_collab_segment("architecture."));

            CollabLease json_probe{};
            json_probe.lease_id = "lease-json-ttl-check";
            json_probe.scope = LeaseScope::CellLayer;
            json_probe.cell_id = "cell_0_0";
            json_probe.layer_name = "architecture";
            json_probe.author_id = "alice";
            json_probe.ttl_ms = 300000ULL;
            const scene::JsonValue lj = collab_lease_to_json(json_probe);
            const scene::JsonValue* ttl_v = lj.find("ttl_ms");
            STRATUM_EXPECT_TRUE(ttl_v != nullptr && ttl_v->is_string() && ttl_v->string_val == "300000");
            const std::string lj_dump = scene::dump_json(lj, 0);
            STRATUM_EXPECT_TRUE(lj_dump.find("3e+05") == std::string::npos);

#if !defined(_WIN32)
            // 4a. Symlinked .stratum_revisions MUST refuse commit_layer without writing outside world_dir
            {
                const fs::path w_rev = work.path / "rev_sym_world";
                const fs::path out_rev = work.path / "outside_revisions";
                std::error_code ec;
                fs::create_directories(out_rev, ec);
                auto b2 = bake_fast_4x4km_pcg_world(w_rev, 42027ULL);
                STRATUM_EXPECT_TRUE(b2.has_value());
                if (b2) {
                    STRATUM_EXPECT_TRUE(init_collab_world(w_rev).has_value());
                    fs::create_symlink(out_rev, w_rev / ".stratum_revisions", ec);
                    if (!ec) {
                        CommitLayerRequest rreq{};
                        rreq.cell_id = "cell_0_0";
                        rreq.layer_name = "architecture";
                        rreq.author_id = "alice";
                        rreq.condition = scene::SceneWriteCondition::must_be_absent();
                        rreq.scene.name = "cell_0_0_arch";
                        rreq.scene.entities.push_back(make_box_entity("Escaped", Float3{0.0f, 1.0f, 0.0f}));
                        auto rres = commit_layer(w_rev, rreq);
                        STRATUM_EXPECT_FALSE(rres.has_value());
                        STRATUM_EXPECT_TRUE(fs::is_empty(out_rev, ec) && !ec);
                    }
                }
            }

            // 4b. Symlinked .stratum_leases MUST refuse init_collab_world & acquire_lease without creating .coord.lock outside!
            {
                const fs::path w_ls = work.path / "lease_sym_world";
                const fs::path out_ls = work.path / "outside_leases";
                std::error_code ec;
                fs::create_directories(out_ls, ec);
                auto b3 = bake_fast_4x4km_pcg_world(w_ls, 42028ULL);
                STRATUM_EXPECT_TRUE(b3.has_value());
                if (b3) {
                    fs::create_symlink(out_ls, w_ls / ".stratum_leases", ec);
                    if (!ec) {
                        STRATUM_EXPECT_FALSE(init_collab_world(w_ls).has_value());
                        STRATUM_EXPECT_FALSE(acquire_lease(w_ls, make_cl("cell_0_0", "lighting", "alice", "s1")).has_value());
                        STRATUM_EXPECT_TRUE(fs::is_empty(out_ls, ec) && !ec);
                    }
                }
            }

            // 4c. Symlinked world_dir WITH trailing slash MUST be refused
            {
                const fs::path sym_world = work.path / "sym_world_dir";
                std::error_code ec;
                fs::create_symlink(world_dir, sym_world, ec);
                if (!ec) {
                    STRATUM_EXPECT_FALSE(init_collab_world(fs::path(sym_world.string() + "/")).has_value());
                    STRATUM_EXPECT_FALSE(acquire_lease(
                        fs::path(sym_world.string() + "/"), make_cl("cell_0_0", "lighting", "alice", "s1")).has_value());
                }
            }
#endif

            // 4d. MCP backslash traversal, UNC, Windows drive-relative, NTFS ADS & symlink rejection
            {
                mcp::AuthoringSession sess;
                mcp::AuthoringSessionConfig scfg{};
                scfg.project_dir = world_dir;
                scfg.headless = true;
                STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

                for (const char* bad_wdir : {
                         "..\\escape", "sub\\..\\escape", "C:relative",
                         "\\\\server\\share", "//server/share", "world:ads"}) {
                    scene::JsonValue a = scene::JsonValue::make_object();
                    a.set("world_dir", std::string(bad_wdir));
                    a.set("scope", "cell_layer");
                    a.set("cell_id", "cell_0_0");
                    a.set("layer_name", "lighting");
                    a.set("author_id", "alice");
                    STRATUM_EXPECT_FALSE(sess.call_tool("world.lease_acquire", a).has_value());
                }

                for (const char* bad_sp : {
                         "..\\outside.stscene", "cells\\..\\outside.stscene", "C:rel.stscene",
                         "\\\\server\\share\\a.stscene", "//server/share/a.stscene", "a.stscene:evil_ads"}) {
                    scene::JsonValue a = scene::JsonValue::make_object();
                    a.set("cell_id", "cell_0_0");
                    a.set("layer_name", "lighting");
                    a.set("author_id", "alice");
                    a.set("scene_path", std::string(bad_sp));
                    STRATUM_EXPECT_FALSE(sess.call_tool("world.layer_commit", a).has_value());
                }

#if !defined(_WIN32)
                const fs::path real_outside = work.path / "outside_scene.stscene";
                scene::SceneDocument tmp_doc{};
                tmp_doc.name = "outside";
                tmp_doc.entities.push_back(make_box_entity("OutsideEnt", Float3{0.0f, 1.0f, 0.0f}));
                STRATUM_EXPECT_TRUE(scene::save_stscene(real_outside, tmp_doc).has_value());

                const fs::path sym_scene = world_dir / "sym_input.stscene";
                std::error_code sec;
                fs::create_symlink(real_outside, sym_scene, sec);
                if (!sec) {
                    // Relative symlink scene_path -> refused
                    scene::JsonValue a1 = scene::JsonValue::make_object();
                    a1.set("cell_id", "cell_0_3");
                    a1.set("layer_name", "vfx_dressing");
                    a1.set("author_id", "alice");
                    a1.set("scene_path", "sym_input.stscene");
                    STRATUM_EXPECT_FALSE(sess.call_tool("world.layer_commit", a1).has_value());

                    // Absolute symlink scene_path -> refused
                    scene::JsonValue a2 = a1;
                    a2.set("scene_path", sym_scene.string());
                    STRATUM_EXPECT_FALSE(sess.call_tool("world.layer_commit", a2).has_value());
                    fs::remove(sym_scene, sec);
                }

                // Symlinked world_dir via MCP (including trailing slash) -> refused
                const fs::path mcp_sym_world = work.path / "mcp_sym_world";
                fs::create_symlink(world_dir, mcp_sym_world, sec);
                if (!sec) {
                    scene::JsonValue aw = scene::JsonValue::make_object();
                    aw.set("world_dir", mcp_sym_world.string() + "/");
                    aw.set("scope", "cell_layer");
                    aw.set("cell_id", "cell_0_3");
                    aw.set("layer_name", "vfx_dressing");
                    aw.set("author_id", "alice");
                    STRATUM_EXPECT_FALSE(sess.call_tool("world.lease_acquire", aw).has_value());
                    fs::remove(mcp_sym_world, sec);
                }
#endif
                sess.shutdown();
            }
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    if (argc > 0 && argv[0] != nullptr) {
        g_self_exe_path = argv[0];
    }

#if !defined(_WIN32)
    if (argc >= 6 && std::string_view(argv[1]) == "--collab-stress-worker") {
        const fs::path world_dir(argv[2]);
        const uint32_t worker_idx = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
        const fs::path barrier_dir(argv[4]);
        const fs::path result_path(argv[5]);
        const StressWorkerSummary s = run_collab_stress_worker(world_dir, worker_idx, barrier_dir);

        scene::JsonValue j = scene::JsonValue::make_object();
        j.set("ok", s.ok);
        j.set("worker_idx", static_cast<uint64_t>(s.worker_idx));
        j.set("disjoint_commits", static_cast<uint64_t>(s.disjoint_commits));
        j.set("disjoint_lease_conflicts", static_cast<uint64_t>(s.disjoint_lease_conflicts));
        j.set("shared_commits", static_cast<uint64_t>(s.shared_commits));
        j.set("shared_merge_commits", static_cast<uint64_t>(s.shared_merge_commits));
        j.set("shared_retries", static_cast<uint64_t>(s.shared_retries));
        j.set("live_bytes", s.live_bytes);
        j.set("error", s.error);
        (void)write_text_file(result_path, scene::dump_json(j, 2) + "\n");
        if (!s.ok) {
            std::fprintf(stderr, "collab stress worker %u failed: %s\n", worker_idx, s.error.c_str());
        }
        return s.ok ? 0 : 1;
    }

    if (argc >= 6 && std::string_view(argv[1]) == "--collab-live-lease-child") {
        const fs::path world_dir(argv[2]);
        const fs::path ready_flag(argv[3]);
        const fs::path stop_flag(argv[4]);
        const uint64_t ttl_ms = static_cast<uint64_t>(std::strtoull(argv[5], nullptr, 10));
        return run_live_lease_child_mode(world_dir, ready_flag, stop_flag, ttl_ms);
    }
#endif

    const int rc = stratum::run_all_tests();
    release_all_inproc_lease_handles();
    const uint64_t final_live = MemoryTracker::total_live_bytes();
    if (final_live != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_collab_world_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(final_live));
        return 1;
    }
    return rc;
}
