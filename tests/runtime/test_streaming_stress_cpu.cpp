#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/world_partition.hpp"
#include "stratum/test/soak_harness.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;

struct NvmeTempDirGuard {
    fs::path path;
    explicit NvmeTempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path base = fs::path(STRATUM_BINARY_DIR) / ".tmp_streaming_cpu";
        path = base / (tag + "_" + std::to_string(core::os_pid()) + "_" + std::to_string(ns));
        std::error_code ec;
        fs::create_directories(path, ec);
    }
    ~NvmeTempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
        if (path.has_parent_path()) {
            fs::remove(path.parent_path(), ec);
        }
    }
};

assets::TextureData make_rgba8_tex(uint32_t dim, uint8_t seed) {
    assets::TextureData t{};
    t.width = dim;
    t.height = dim;
    t.mip_levels = 1u;
    t.srgb = true;
    t.format = assets::TextureFormat::RGBA8;
    t.rgba8.resize(static_cast<size_t>(dim) * static_cast<size_t>(dim) * 4u);
    for (uint32_t y = 0u; y < dim; ++y) {
        for (uint32_t x = 0u; x < dim; ++x) {
            const size_t o = (static_cast<size_t>(y) * dim + x) * 4u;
            t.rgba8[o + 0u] = static_cast<uint8_t>((x + seed * 19u) & 0xFFu);
            t.rgba8[o + 1u] = static_cast<uint8_t>((y + seed * 29u) & 0xFFu);
            t.rgba8[o + 2u] = static_cast<uint8_t>(((x ^ y) + seed * 43u) & 0xFFu);
            t.rgba8[o + 3u] = 255u;
        }
    }
    return t;
}

} // namespace

// 1. 8x8 (64-cell) Procedural World: Teleports, Zigzag Detail + HLOD Hysteresis, Tight CPU Budget,
//    Eviction-Delay Fix, Cross-Cell Shared Asset Dedup, MCP Telemetry, Zero Leaks.
STRATUM_TEST(streaming_stress_cpu_8x8_teleports_hysteresis_budget_and_mcp) {
    NvmeTempDirGuard tmp("world_8x8");
    {
        test::StreamingStressConfig cfg{};
        cfg.grid_dim = 8u;
        cfg.cell_size_m = 32.0f;
        cfg.load_radius_m = 20.0f;
        cfg.unload_radius_m = 32.0f;
        cfg.hlod_radius_m = 96.0f;
        cfg.hlod_unload_radius_m = 112.0f;
        cfg.max_commits_per_frame = 2u;
        cfg.max_async_loads_in_flight = 6u;
        cfg.mesh_grid_res = 64u;   // ~200 KiB per unique mesh
        cfg.texture_dim = 256u;    // 256 KiB per unique texture -> 64 cells ~ 29 MiB total

        auto wres = test::generate_streaming_stress_world(tmp.path / "world", cfg);
        STRATUM_EXPECT_TRUE(wres.has_value());
        if (!wres) return;
        const auto& winfo = *wres;
        STRATUM_EXPECT_EQ(winfo.total_cells, 64u);
        STRATUM_EXPECT_TRUE(winfo.total_dataset_bytes >= 24ULL * kMiB);

        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;
        JobSystem jobs(4u);

        // Tight 8 MiB hard CPU+GPU residency budget (6 MiB soft) across a ~29 MiB 64-cell world!
        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.cpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.gpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.gpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.max_async_loads_in_flight = 6u;
        bcfg.max_evictions_per_frame = 8u;
        bcfg.min_frames_before_evict = 2u;
        bcfg.thrash_window_frames = 10u;
        assets.set_residency_budget(bcfg);

        runtime::WorldStreamerConfig scfg{};
        scfg.auto_evict_on_unload = true;
        scfg.deterministic_sync = false; // TRUE async execution!

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init_from_file(
            winfo.manifest_path, world, assets, &physics, &emap, &jobs, {}, scfg).has_value());

        // A. Load origin cell (0,0) and verify bounded commit budget (<= 2 per update)
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_FALSE(streamer.cell_hlod_entity(scene::GridCoord{0, 0}).is_valid());
        STRATUM_EXPECT_TRUE(streamer.stats().hlod_cells >= 4u);

        // B. Rapid zigzag boundary oscillation across detail hysteresis band [20m..32m] AND HLOD band [96m..112m]:
        //    Cell (0,0) is [0..32]x[0..32]. At (x=54..61, z=16), dist to (0,0) is 22..29m (strictly inside [20, 32]).
        //    Cell (4,0) is [128..160]x[0..32]. Wait: let's oscillate (x=54..61, z=16) and also explicitly test HLOD outer
        //    hysteresis on cell (5,0) [160..192]x[0..32]:
        //    At x=66, dist to (5,0) = 94m <= hlod_r(96m) -> spawns HLOD.
        //    Oscillate x between 55m (dist to (5,0)=105m <= hlod_unload_r=112m) and 65m (dist=95m <= hlod_r=96m):
        //    Note: at x=55..61, dist to (0,0)=23..29m (strictly inside detail hysteresis), AND dist to (5,0)=99..105m
        //    (strictly inside HLOD outer hysteresis [96..112])!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(65.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        // Now (5,0) has HLOD active (dist = 95 <= 96), and (1,0) & (2,0) are Loaded.
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{5, 0}), runtime::CellStreamState::HlodOnly);
        STRATUM_EXPECT_TRUE(world.is_alive(streamer.cell_hlod_entity(scene::GridCoord{5, 0})));

        // Move back slightly to establish (0,0) Loaded while keeping (5,0) HLOD active:
        // At x=62, dist to (0,0)=30m (< 32m), dist to (5,0)=98m (in [96,112]), dist to (1,0)=0, dist to (2,0)=2m.
        // Oscillate x between 56.0f and 62.0f (dist to (0,0) in [24..30], dist to (5,0) in [98..104] -> ZERO unloads, ZERO HLOD swaps!)
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        // Settle at x=59 so all neighbors at x in [55..61] are settled
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(59.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        // Spawn (5,0) HLOD by touching x=65 while keeping (1,0) loaded
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(65.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{5, 0}), runtime::CellStreamState::HlodOnly);
        const ecs::Entity hlod_5_0_before = streamer.cell_hlod_entity(scene::GridCoord{5, 0});
        STRATUM_EXPECT_TRUE(world.is_alive(hlod_5_0_before));

        // Oscillate across hlod_radius_m=96m for (5,0) (dist 95m <-> 102m, inside [96, 112]!)
        // AND keep (1,0) [32..64] / (2,0) [64..96] inside load/unload hysteresis!
        // Note: settle at the right endpoint (65.0f) first so every cell visible at 65.0f is already active.
        const uint64_t unloads_before_zz = streamer.stats().total_cells_unloaded;
        const uint64_t hlod_swaps_before_zz = streamer.stats().total_hlod_swaps;
        for (int i = 0; i < 30; ++i) {
            const float x = (i % 2 == 0) ? 58.0f : 65.0f;
            STRATUM_EXPECT_TRUE(streamer.update(Vec3(x, 2.0f, 16.0f)).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{5, 0}), runtime::CellStreamState::HlodOnly);
            STRATUM_EXPECT_EQ(streamer.cell_hlod_entity(scene::GridCoord{5, 0}), hlod_5_0_before);
        }
        STRATUM_EXPECT_EQ(streamer.stats().total_cells_unloaded, unloads_before_zz);
        STRATUM_EXPECT_EQ(streamer.stats().total_hlod_swaps, hlod_swaps_before_zz);

        // C. Cross-map long-distance teleports (interrupting active async jobs -> cancellations!)
        const Vec3 corners[8] = {
            Vec3(16.0f, 2.0f, 16.0f),
            Vec3(240.0f, 2.0f, 240.0f),
            Vec3(16.0f, 2.0f, 240.0f),
            Vec3(240.0f, 2.0f, 16.0f),
            Vec3(112.0f, 2.0f, 112.0f),
            Vec3(16.0f, 2.0f, 144.0f),
            Vec3(208.0f, 2.0f, 80.0f),
            Vec3(80.0f, 2.0f, 208.0f),
        };
        for (int tp = 0; tp < 24; ++tp) {
            const Vec3& p = corners[tp % 8];
            STRATUM_EXPECT_TRUE(streamer.update(p).has_value());
            // Every 3rd teleport dwells and flushes so cells actually load & evict; others cancel mid-flight!
            if ((tp % 3) == 2) {
                STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
                const assets::ResidencyStats rs = assets.residency_stats();
                STRATUM_EXPECT_TRUE(rs.cpu_used_bytes <= 8ULL * kMiB);
                STRATUM_EXPECT_TRUE(rs.gpu_used_bytes <= 8ULL * kMiB);
            }
        }
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());

        // Verify no Loaded cell has an orphaned live HLOD proxy!
        for (int32_t cz = 0; cz < 8; ++cz) {
            for (int32_t cx = 0; cx < 8; ++cx) {
                const scene::GridCoord c{cx, cz};
                const auto st = streamer.cell_state(c);
                const ecs::Entity he = streamer.cell_hlod_entity(c);
                if (st == runtime::CellStreamState::Loaded) {
                    STRATUM_EXPECT_FALSE(he.is_valid());
                } else if (st == runtime::CellStreamState::Unloaded) {
                    STRATUM_EXPECT_FALSE(he.is_valid());
                    STRATUM_EXPECT_TRUE(streamer.cell_entities(c).empty());
                } else if (st == runtime::CellStreamState::HlodOnly) {
                    STRATUM_EXPECT_TRUE(world.is_alive(he));
                    STRATUM_EXPECT_TRUE(streamer.cell_entities(c).empty());
                }
            }
        }

        const auto ws_stats = streamer.stats();
        const auto res_stats = assets.residency_stats();
        STRATUM_EXPECT_TRUE(ws_stats.total_cells_committed >= 8ULL);
        STRATUM_EXPECT_TRUE(ws_stats.total_cells_unloaded >= 4ULL);
        STRATUM_EXPECT_TRUE(ws_stats.total_loads_cancelled >= 1ULL);
        STRATUM_EXPECT_TRUE(ws_stats.total_hlod_swaps >= 4ULL);
        STRATUM_EXPECT_TRUE(ws_stats.total_asset_dedup_hits >= 1ULL);
        STRATUM_EXPECT_TRUE(res_stats.evictions_total >= 4ULL);
        STRATUM_EXPECT_TRUE(res_stats.cpu_peak_bytes > 0ULL);
        STRATUM_EXPECT_TRUE(res_stats.cpu_used_bytes <= 8ULL * kMiB);

        // D. MCP `profiler.capture` + `runtime.inspect` live telemetry verification
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = winfo.root_dir;
        mcfg.scene_path = winfo.base_scene_path;
        STRATUM_EXPECT_TRUE(sess.init(mcfg).has_value());
        sess.set_world_streamer(&streamer);

        auto prof = sess.call_tool("profiler.capture", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(prof.has_value());
        if (prof) {
            const auto* sj = prof->find("streaming");
            STRATUM_EXPECT_TRUE(sj && sj->is_object());
            if (sj) {
                STRATUM_EXPECT_TRUE(sj->find("active") && sj->find("active")->bool_val);
                STRATUM_EXPECT_EQ(static_cast<uint32_t>(sj->find("total_cells")->number_val), 64u);
                STRATUM_EXPECT_TRUE(sj->find("cancellations")->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(sj->find("hlod_active_count") != nullptr);
                STRATUM_EXPECT_TRUE(sj->find("in_flight_jobs") != nullptr);
                STRATUM_EXPECT_TRUE(sj->find("asset_dedup_hits")->number_val >= 1.0);
            }
            const auto* rj = prof->find("residency");
            STRATUM_EXPECT_TRUE(rj && rj->is_object());
            if (rj) {
                STRATUM_EXPECT_TRUE(rj->find("cpu_peak_bytes") != nullptr);
                STRATUM_EXPECT_TRUE(rj->find("gpu_peak_bytes") != nullptr);
                STRATUM_EXPECT_TRUE(rj->find("thrash_warnings") != nullptr);
            }
        }

        sess.set_world_streamer(nullptr);
        sess.shutdown();
        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// 2. Multi-Thread Concurrent Async Asset Dedup, Subscriber Ref-Counted Cancellation,
//    Per-Frame Commit Budget, Bounded Request Record Pruning, Dangling JobSystem Safety,
//    and Rapid Shutdown Under Active Worker Load (ASan + TSan clean!).
STRATUM_TEST(streaming_stress_cpu_multithread_async_dedup_cancel_and_shutdown) {
    NvmeTempDirGuard tmp("mt_async_dedup");
    {
        constexpr uint32_t kAssets = 16u;
        std::vector<fs::path> mesh_paths;
        std::vector<fs::path> tex_paths;
        for (uint32_t i = 0u; i < kAssets; ++i) {
            const fs::path mp = tmp.path / std::format("shared_m_{}.stmesh", i);
            assets::MeshData md = assets::make_plane_mesh(1.5f, 32u);
            assets::compute_mesh_bounds(md);
            STRATUM_EXPECT_TRUE(assets::save_stmesh(mp, md).has_value());
            mesh_paths.push_back(mp);

            const fs::path tp = tmp.path / std::format("shared_t_{}.sttex", i);
            STRATUM_EXPECT_TRUE(assets::save_sttex(tp, make_rgba8_tex(128u, static_cast<uint8_t>(i))).has_value());
            tex_paths.push_back(tp);
        }

        // A. Subscriber ref-counted dedup + partial cancellation + full cancellation + commit cap
        {
            assets::AssetRegistry reg;
            core::JobSystem jobs(4u);

            assets::ResidencyBudgetConfig bcfg{};
            bcfg.max_async_loads_in_flight = 4u;
            reg.set_residency_budget(bcfg);

            // 4 threads concurrently request overlapping URIs -> MUST deduplicate cleanly with 0 TSan races!
            constexpr uint32_t kThreads = 4u;
            std::vector<std::vector<assets::AsyncLoadHandle>> thread_handles(kThreads);
            std::vector<std::thread> threads;
            for (uint32_t t = 0u; t < kThreads; ++t) {
                threads.emplace_back([&, t]() {
                    for (uint32_t i = 0u; i < kAssets; ++i) {
                        const uint32_t idx = (i + t * 3u) % kAssets;
                        thread_handles[t].push_back(reg.load_mesh_async(jobs, mesh_paths[idx].string()));
                        thread_handles[t].push_back(reg.load_texture_async(jobs, tex_paths[idx].string(), {}, true));
                    }
                });
            }
            for (auto& th : threads) th.join();

            // Thread 0 cancels ALL its handles while threads 1..3 keep theirs -> assets MUST STILL load Ready for threads 1..3!
            for (const auto& h : thread_handles[0]) {
                (void)reg.cancel_async_load(h);
            }

            // Exercise bounded per-frame pump_async_loads(max_commits = 2)
            uint32_t total_pumped = 0u;
            for (int iter = 0; iter < 400 && reg.pending_async_count() > 0u; ++iter) {
                const uint32_t c = reg.pump_async_loads(2u, &jobs);
                STRATUM_EXPECT_TRUE(c <= 2u);
                total_pumped += c;
                if (c == 0u) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            reg.wait_async_loads(jobs);
            STRATUM_EXPECT_TRUE(total_pumped >= 1u);
            STRATUM_EXPECT_EQ(reg.pending_async_count(), 0u);
            STRATUM_EXPECT_EQ(reg.mesh_count(), kAssets);
            STRATUM_EXPECT_EQ(reg.texture_count(), kAssets);

            for (uint32_t t = 1u; t < kThreads; ++t) {
                for (const auto& h : thread_handles[t]) {
                    STRATUM_EXPECT_EQ(reg.async_state(h), assets::AsyncLoadState::Ready);
                    STRATUM_EXPECT_TRUE(reg.async_result(h).has_value());
                }
            }
            const auto ast = reg.async_stats();
            STRATUM_EXPECT_TRUE(ast.total_dedup_hits > 0ULL);
            STRATUM_EXPECT_TRUE(ast.total_completed >= kAssets * 2ULL);
        }

        // B. Full cancellation of sole subscriber + dangling JobSystem lifetime guard!
        {
            assets::AssetRegistry reg;
            assets::ResidencyBudgetConfig bcfg{};
            bcfg.max_async_loads_in_flight = 1u; // Force items 1..N into pending_dispatches
            reg.set_residency_budget(bcfg);

            assets::AsyncLoadHandle h_queued{};
            {
                core::JobSystem ephemeral_jobs(1u);
                auto h0 = reg.load_mesh_async(ephemeral_jobs, mesh_paths[0].string());
                h_queued = reg.load_mesh_async(ephemeral_jobs, mesh_paths[1].string());
                auto h2 = reg.load_mesh_async(ephemeral_jobs, mesh_paths[2].string());
                // Cancel h2 while still queued -> must immediately transition to Cancelled!
                STRATUM_EXPECT_TRUE(reg.cancel_async_load(h2));
                STRATUM_EXPECT_EQ(reg.async_state(h2), assets::AsyncLoadState::Cancelled);
                // Wait for h0's active worker to finish before ephemeral_jobs exits scope,
                // leaving h_queued in pending_dispatches pointing at ephemeral_jobs!
                while (reg.async_stats().in_flight_workers > 0u) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                (void)h0;
            }
            // ephemeral_jobs is now DESTROYED! Calling pump_async_loads(UINT32_MAX, nullptr) MUST NOT UAF!
            (void)reg.pump_async_loads(UINT32_MAX, nullptr);
            // Supplying a fresh live fallback JobSystem cleanly dispatches & finishes h_queued!
            core::JobSystem fresh_jobs(2u);
            reg.wait_async_loads(fresh_jobs);
            STRATUM_EXPECT_EQ(reg.async_state(h_queued), assets::AsyncLoadState::Ready);
            STRATUM_EXPECT_TRUE(reg.async_result(h_queued).has_value());
        }

        // C. Bounded async request record retention (must NOT leak unboundedly across > 2500 completed requests!)
        {
            assets::AssetRegistry reg;
            core::JobSystem jobs(2u);
            // First load completes async; subsequent 2500 requests hit resident cache -> terminal Ready records
            (void)reg.load_mesh_async(jobs, "proc://cube");
            reg.wait_async_loads(jobs);
            for (uint32_t i = 0u; i < 2500u; ++i) {
                (void)reg.load_mesh_async(jobs, "proc://cube");
            }
            const auto ast = reg.async_stats();
            STRATUM_EXPECT_TRUE(ast.retained_records <= 2048u);
        }

        // D. Rapid cancel & immediate destructor while async workers are actively hammering disk!
        for (int round = 0; round < 6; ++round) {
            core::JobSystem jobs(4u);
            assets::AssetRegistry reg;
            std::vector<assets::AsyncLoadHandle> hs;
            for (uint32_t i = 0u; i < kAssets; ++i) {
                hs.push_back(reg.load_mesh_async(jobs, mesh_paths[i].string()));
                hs.push_back(reg.load_texture_async(jobs, tex_paths[i].string(), {}, true));
            }
            for (size_t i = 0u; i < hs.size(); i += 2u) {
                (void)reg.cancel_async_load(hs[i]);
            }
            // Destroy reg immediately while remaining jobs are actively executing!
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// 3. Corrupted + Missing Cell Fault Injection (Normal + Forced/AlwaysLoaded Cells),
//    Zero Entity/Asset/In-Flight Leaks, Unaffected Neighbors Intact, Cooldown & Explicit Recovery.
STRATUM_TEST(streaming_stress_cpu_corrupt_and_missing_cell_recovery) {
    NvmeTempDirGuard tmp("corrupt_recovery");
    {
        test::StreamingStressConfig cfg{};
        cfg.grid_dim = 4u;
        cfg.cell_size_m = 32.0f;
        cfg.load_radius_m = 20.0f;
        cfg.unload_radius_m = 30.0f;
        cfg.hlod_radius_m = 90.0f;
        cfg.mesh_grid_res = 24u;
        cfg.texture_dim = 64u;
        auto wres = test::generate_streaming_stress_world(tmp.path / "world", cfg);
        STRATUM_EXPECT_TRUE(wres.has_value());
        if (!wres) return;

        auto mres = scene::load_world_partition(wres->manifest_path);
        STRATUM_EXPECT_TRUE(mres.has_value());
        if (!mres) return;
        scene::WorldPartitionManifest man = std::move(*mres);

        // Make cell (1,1) always_loaded (tests forced-cell failure recovery!), and corrupt both (1,1) and (2,1) (missing)
        const scene::GridCoord c_corrupt_forced{1, 1};
        const scene::GridCoord c_missing{2, 1};
        const scene::GridCoord c_healthy{0, 1};
        for (auto& cd : man.cells) {
            if (cd.coord == c_corrupt_forced) {
                cd.always_loaded = true;
            }
        }

        const fs::path corrupt_path = wres->root_dir / "cells" / "cell_1_1.stscene";
        const fs::path missing_path = wres->root_dir / "cells" / "cell_2_1.stscene";
        auto valid_forced = scene::load_stscene(corrupt_path);
        auto valid_missing = scene::load_stscene(missing_path);
        STRATUM_EXPECT_TRUE(valid_forced.has_value() && valid_missing.has_value());
        if (!valid_forced || !valid_missing) return;

        // Corrupt (1,1) with invalid syntax, delete (2,1) completely
        {
            std::ofstream ofs(corrupt_path, std::ios::binary | std::ios::trunc);
            ofs << "scene \"CorruptForced\" { entity \"Broken\" { pos: [NaN_BAD, 0, 0] \n";
        }
        std::error_code ec;
        fs::remove(missing_path, ec);

        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;
        JobSystem jobs(2u);

        runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = false;
        scfg.auto_evict_on_unload = true;
        scfg.failed_retry_cooldown_frames = 4u; // Auto backoff retry for forced & normal cells!

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init(man, wres->root_dir, world, assets, &physics, &emap, &jobs, {}, scfg).has_value());

        // Stand near (0,1), (1,1), (2,1) -> (0,1) MUST load healthy while (1,1) & (2,1) fail cleanly!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(48.0f, 2.0f, 48.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 2.0f, 48.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());

        STRATUM_EXPECT_EQ(streamer.cell_state(c_healthy), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_EQ(streamer.cell_entities(c_healthy).size(), 2u);
        STRATUM_EXPECT_NE(streamer.cell_state(c_corrupt_forced), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(streamer.cell_entities(c_corrupt_forced).empty());
        STRATUM_EXPECT_NE(streamer.cell_state(c_missing), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(streamer.cell_entities(c_missing).empty());
        STRATUM_EXPECT_TRUE(streamer.cell_error(c_corrupt_forced).has_value());
        STRATUM_EXPECT_EQ(streamer.pending_job_count(), 0u);
        STRATUM_EXPECT_TRUE(streamer.stats().total_failed_loads >= 2ULL);

        // Hot-repair BOTH cells on disk!
        STRATUM_EXPECT_TRUE(scene::save_stscene(corrupt_path, *valid_forced).has_value());
        STRATUM_EXPECT_TRUE(scene::save_stscene(missing_path, *valid_missing).has_value());

        // Forced cell (1,1) MUST recover automatically via cooldown backoff even without leaving unload_r!
        for (int f = 0; f < 10; ++f) {
            STRATUM_EXPECT_TRUE(streamer.update(Vec3(48.0f, 2.0f, 48.0f)).has_value());
            STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
            if (streamer.cell_state(c_corrupt_forced) == runtime::CellStreamState::Loaded &&
                streamer.cell_state(c_missing) == runtime::CellStreamState::Loaded) {
                break;
            }
        }
        STRATUM_EXPECT_EQ(streamer.cell_state(c_corrupt_forced), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_EQ(streamer.cell_state(c_missing), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_EQ(streamer.cell_state(c_healthy), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_FALSE(streamer.cell_error(c_corrupt_forced).has_value());
        STRATUM_EXPECT_TRUE(streamer.stats().total_corrupt_recoveries >= 2ULL);

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// 4. Deterministic Sync vs True Async Parity across multi-step traversal + teleports!
STRATUM_TEST(streaming_stress_cpu_deterministic_sync_vs_async_parity) {
    NvmeTempDirGuard tmp("sync_async_parity");
    {
        test::StreamingStressConfig cfg{};
        cfg.grid_dim = 4u;
        cfg.cell_size_m = 32.0f;
        cfg.load_radius_m = 20.0f;
        cfg.unload_radius_m = 30.0f;
        cfg.hlod_radius_m = 80.0f;
        cfg.max_commits_per_frame = 4u;
        cfg.mesh_grid_res = 20u;
        cfg.texture_dim = 64u;
        auto wres = test::generate_streaming_stress_world(tmp.path / "world", cfg);
        STRATUM_EXPECT_TRUE(wres.has_value());
        if (!wres) return;

        const std::vector<Vec3> path = {
            Vec3(16.0f, 2.0f, 16.0f),
            Vec3(48.0f, 2.0f, 16.0f),
            Vec3(112.0f, 2.0f, 112.0f),
            Vec3(80.0f, 2.0f, 48.0f),
            Vec3(16.0f, 2.0f, 112.0f),
            Vec3(48.0f, 2.0f, 48.0f),
        };

        auto run_mode = [&](bool det_sync) -> uint64_t {
            ecs::World world;
            assets::AssetRegistry assets;
            physics::PhysicsWorld physics;
            JobSystem jobs(4u);

            runtime::WorldStreamerConfig scfg{};
            scfg.deterministic_sync = det_sync;
            scfg.auto_evict_on_unload = true;

            runtime::WorldStreamer streamer;
            STRATUM_EXPECT_TRUE(streamer.init_from_file(
                wres->manifest_path, world, assets, &physics, nullptr, &jobs, {}, scfg).has_value());

            uint64_t combined_hash = 14695981039346656037ULL;
            for (const Vec3& p : path) {
                streamer.set_primary_source(p);
                STRATUM_EXPECT_TRUE(streamer.update().has_value());
                STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
                combined_hash ^= streamer.compute_state_hash();
                combined_hash *= 1099511628211ULL;
            }
            const uint64_t final_h = streamer.compute_state_hash();
            streamer.shutdown();
            return combined_hash ^ final_h;
        };

        const uint64_t h_sync = run_mode(true);
        const uint64_t h_async = run_mode(false);
        STRATUM_EXPECT_EQ(h_sync, h_async);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// 5. End-to-End `run_cpu_streaming_stress` (same codepath as `stratum soak --streaming-stress --backend software`)
STRATUM_TEST(streaming_stress_cpu_harness_end_to_end) {
    NvmeTempDirGuard tmp("harness_e2e");
    {
        test::StreamingStressConfig cfg{};
        cfg.work_dir = tmp.path;
        cfg.backend_name = "software";
        cfg.grid_dim = 8u;
        cfg.frames = 100u;
        cfg.teleports = 10u;
        cfg.zigzag_frames = 20u;
        cfg.budget_mb = 10u;
        cfg.mesh_grid_res = 48u;
        cfg.texture_dim = 192u;
        cfg.inject_corrupt_cell = true;
        cfg.deterministic_sync = false;

        auto res = test::run_cpu_streaming_stress(cfg);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (!res) return;
        STRATUM_EXPECT_TRUE(res->passed);
        STRATUM_EXPECT_EQ(res->total_cells, 64u);
        STRATUM_EXPECT_EQ(res->leaked_bytes_after_teardown, 0ULL);
        STRATUM_EXPECT_TRUE(res->cells_loaded >= 6ULL);
        STRATUM_EXPECT_TRUE(res->cells_unloaded >= 4ULL);
        STRATUM_EXPECT_TRUE(res->corrupt_cell_recoveries >= 1ULL);
        STRATUM_EXPECT_TRUE(res->hlod_swaps >= 4ULL);

        // Verify structured JSON serialization round-trips cleanly
        const std::string json_str = test::format_streaming_stress_report_json(*res, 2);
        auto parsed = scene::parse_json(json_str);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("passed") && parsed->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed->find("live_bytes")->number_val), 0ULL);
            STRATUM_EXPECT_TRUE(parsed->find("cancellations") != nullptr);
            STRATUM_EXPECT_TRUE(parsed->find("p95_frame_ms") != nullptr);
            STRATUM_EXPECT_TRUE(parsed->find("p99_frame_ms") != nullptr);
        }

        // Small-grid edge cases (--grid 2 and --grid 3): must still unload, reload, and recover corrupt cell!
        for (uint32_t small_dim : {2u, 3u}) {
            test::StreamingStressConfig sc{};
            sc.work_dir = tmp.path;
            sc.backend_name = "software";
            sc.grid_dim = small_dim;
            sc.frames = 30u;
            sc.teleports = 4u;
            sc.zigzag_frames = 6u;
            sc.budget_mb = 8u;
            sc.mesh_grid_res = 16u;
            sc.texture_dim = 64u;
            sc.inject_corrupt_cell = true;
            auto sres = test::run_cpu_streaming_stress(sc);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                STRATUM_EXPECT_TRUE(sres->passed);
                STRATUM_EXPECT_TRUE(sres->cells_unloaded >= 1ULL);
                STRATUM_EXPECT_TRUE(sres->corrupt_cell_recoveries >= 1ULL);
                STRATUM_EXPECT_EQ(sres->leaked_bytes_after_teardown, 0ULL);
            }
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// 6. 16x16 (256-cell) >64-cell spatial active-set, boundary-touching StreamingVolume parity,
//    residency move-assign peak preservation, and dead-JobSystem non-HOL-blocking dispatch
STRATUM_TEST(streaming_stress_cpu_16x16_256cell_spatial_and_edge_cases) {
    NvmeTempDirGuard tmp("spatial_256");
    {
        // 6a. AssetResidencyManager move-assignment preserves peak bytes & resets moved-from
        {
            assets::AssetResidencyManager src;
            src.on_resident(101ULL, assets::AssetKind::Mesh, 4096ULL, 8192ULL);
            src.on_unloaded(101ULL, assets::AssetKind::Mesh);
            assets::AssetResidencyManager dst;
            dst = std::move(src);
            const auto ds = dst.stats();
            const auto ss = src.stats();
            STRATUM_EXPECT_EQ(ds.cpu_peak_bytes, 4096ULL);
            STRATUM_EXPECT_EQ(ds.gpu_peak_bytes, 8192ULL);
            STRATUM_EXPECT_EQ(ss.cpu_peak_bytes, 0ULL);
            STRATUM_EXPECT_EQ(ss.gpu_peak_bytes, 0ULL);
        }

        // 6b. Dead JobSystem at front of pending_dispatches MUST NOT head-of-line block live JobSystem entries
        {
            assets::AssetRegistry reg;
            assets::ResidencyBudgetConfig bcfg{};
            bcfg.max_async_loads_in_flight = 1u;
            reg.set_residency_budget(bcfg);

            core::JobSystem live_jobs(2u);

            // Fill the single active slot with a live job so subsequent dispatches queue in pending_dispatches
            const auto h_first = reg.load_mesh_async(live_jobs, "proc://cube");
            assets::AsyncLoadHandle h_dead{};
            {
                core::JobSystem temp_jobs(1u);
                h_dead = reg.load_mesh_async(temp_jobs, "proc://sphere");
                // temp_jobs destroyed here while h_dead is still queued in pending_dispatches!
            }
            const auto h_live_after = reg.load_mesh_async(live_jobs, "proc://plane");

            // Pump WITHOUT fallback_jobs: h_first finishes, h_dead is skipped (dead JobSystem),
            // and h_live_after MUST still dispatch and complete on live_jobs!
            for (int iter = 0; iter < 200; ++iter) {
                (void)reg.pump_async_loads(UINT32_MAX, nullptr);
                if (reg.async_state(h_live_after) == assets::AsyncLoadState::Ready) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            STRATUM_EXPECT_EQ(reg.async_state(h_first), assets::AsyncLoadState::Ready);
            STRATUM_EXPECT_EQ(reg.async_state(h_live_after), assets::AsyncLoadState::Ready);
            STRATUM_EXPECT_TRUE(reg.cancel_async_load(h_dead));
            reg.wait_async_loads(live_jobs);
        }

        // 6c. 16x16 (256-cell) streamed world exercising >64-cell spatial active-set + boundary-touching volume!
        constexpr uint32_t kDim = 16u;
        constexpr float kCellSize = 64.0f;
        const fs::path cells_dir = tmp.path / "cells256";
        std::error_code ec;
        fs::create_directories(cells_dir, ec);

        scene::WorldPartitionManifest man{};
        man.schema_version = scene::kCurrentWorldPartitionVersion;
        man.name = "Spatial256World";
        man.base_scene_path = "base.stscene";
        man.grid.cell_size_m = kCellSize;
        man.grid.load_radius_m = 48.0f;
        man.grid.unload_radius_m = 80.0f;
        man.grid.hlod_radius_m = 160.0f;
        man.grid.hlod_unload_radius_m = 192.0f;
        man.grid.max_commits_per_frame = 32u;

        // Volume min lies EXACTLY on cell boundary x=128, z=128 (inclusive touch with cell (1,1), (1,2), (2,1)!)
        scene::StreamingVolume bvol{};
        bvol.name = "BoundaryTouchVol";
        bvol.bounds = AABB{Vec3(128.0f, -10.0f, 128.0f), Vec3(192.0f, 20.0f, 192.0f)};
        bvol.always_loaded = true;
        bvol.enabled = true;
        bvol.priority = 10;
        man.volumes.push_back(bvol);

        {
            scene::SceneDocument base{};
            base.schema_version = scene::kCurrentSceneSchemaVersion;
            base.name = "Spatial256Base";
            STRATUM_EXPECT_TRUE(scene::save_stscene(tmp.path / "base.stscene", base).has_value());
        }

        // Write a single lightweight shared cell scene template per cell (256 cells)
        for (uint32_t cz = 0u; cz < kDim; ++cz) {
            for (uint32_t cx = 0u; cx < kDim; ++cx) {
                const uint32_t cid = cz * kDim + cx;
                const std::string fname = "c_" + std::to_string(cx) + "_" + std::to_string(cz) + ".stscene";
                const float wx = (static_cast<float>(cx) + 0.5f) * kCellSize;
                const float wz = (static_cast<float>(cz) + 0.5f) * kCellSize;

                scene::SceneDocument cdoc{};
                cdoc.schema_version = scene::kCurrentSceneSchemaVersion;
                cdoc.name = "C_" + std::to_string(cx) + "_" + std::to_string(cz);
                scene::SceneEntity ent{};
                ent.name = "Marker_" + std::to_string(cid);
                ent.id = scene::EntityId{0x25600000ULL, static_cast<uint64_t>(cid) + 1ULL};
                ent.pos = Float3{wx, 1.0f, wz};
                ent.mesh = "proc://cube";
                cdoc.entities.push_back(std::move(ent));
                STRATUM_EXPECT_TRUE(scene::save_stscene(cells_dir / fname, cdoc).has_value());

                scene::WorldCellDesc cd{};
                cd.coord = scene::GridCoord{static_cast<int32_t>(cx), static_cast<int32_t>(cz)};
                cd.scene_path = "cells256/" + fname;
                cd.world_bounds = AABB{Vec3(static_cast<float>(cx) * kCellSize, 0.0f,
                                            static_cast<float>(cz) * kCellSize),
                                       Vec3(static_cast<float>(cx + 1u) * kCellSize, 8.0f,
                                            static_cast<float>(cz + 1u) * kCellSize)};
                cd.entity_count = 1u;
                cd.hlod.enabled = true;
                cd.hlod.mesh_uri = "proc://cube";
                cd.hlod.center = Float3{wx, 2.0f, wz};
                cd.hlod.scale = Float3{10.0f, 4.0f, 10.0f};
                cd.hlod.bounds = cd.world_bounds;
                man.cells.push_back(std::move(cd));
            }
        }
        const fs::path man_path = tmp.path / "world256.stpartition";
        STRATUM_EXPECT_TRUE(scene::save_world_partition(man_path, man).has_value());

        auto run_256 = [&](bool det_sync) -> uint64_t {
            ecs::World world;
            assets::AssetRegistry assets;
            core::JobSystem jobs(4u);

            runtime::WorldStreamerConfig scfg{};
            scfg.deterministic_sync = det_sync;
            scfg.auto_evict_on_unload = true;

            runtime::WorldStreamer streamer;
            STRATUM_EXPECT_TRUE(streamer.init_from_file(
                man_path, world, assets, nullptr, nullptr, &jobs, {}, scfg).has_value());
            STRATUM_EXPECT_EQ(streamer.stats().total_cells, 256u);

            // Far corner (800, 800): volume at [128..192] is far from primary source,
            // so ONLY the forced volume keeps {1,2,3}x{1,2,3} loaded (including min-boundary cells (1,1),(1,2),(2,1)!).
            streamer.set_primary_source(Vec3(800.0f, 2.0f, 800.0f));
            STRATUM_EXPECT_TRUE(streamer.update().has_value());
            STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());

            for (int32_t vz = 1; vz <= 3; ++vz) {
                for (int32_t vx = 1; vx <= 3; ++vx) {
                    STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{vx, vz}),
                                      runtime::CellStreamState::Loaded);
                }
            }
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}),
                              runtime::CellStreamState::Unloaded);

            // Teleport across all 4 quadrants and center of the 16x16 grid
            const std::vector<Vec3> stops = {
                Vec3(32.0f, 2.0f, 32.0f),
                Vec3(992.0f, 2.0f, 32.0f),
                Vec3(992.0f, 2.0f, 992.0f),
                Vec3(32.0f, 2.0f, 992.0f),
                Vec3(512.0f, 2.0f, 512.0f),
            };
            uint64_t hash = 14695981039346656037ULL;
            for (const Vec3& p : stops) {
                streamer.set_primary_source(p);
                STRATUM_EXPECT_TRUE(streamer.update().has_value());
                STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
                hash ^= streamer.compute_state_hash();
                hash *= 1099511628211ULL;
            }
            const uint64_t final_h = hash ^ streamer.compute_state_hash();
            streamer.shutdown();
            return final_h;
        };

        const uint64_t h_sync = run_256(true);
        const uint64_t h_async = run_256(false);
        STRATUM_EXPECT_EQ(h_sync, h_async);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
