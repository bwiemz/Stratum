#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/residency_manager.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/world_partition.hpp"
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

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = core::os_temp_dir() / ("stratum_residency_" + tag + "_" + std::to_string(ns));
        std::error_code ec;
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Builds a deterministic ~2 MiB mesh (42,849 verts * 24B + 254,616 idx * 4B = 2,046,840 B)
assets::MeshData make_sized_mesh_2mib(uint32_t seed) {
    assets::MeshData m = assets::make_plane_mesh(2.0f + 0.05f * static_cast<float>(seed), 206u);
    for (size_t i = 0; i < m.vertices.size(); i += 64u) {
        m.vertices[i].pos[1] += 0.01f * static_cast<float>((seed + static_cast<uint32_t>(i)) % 17u);
    }
    assets::compute_mesh_bounds(m);
    return m;
}

// Builds a deterministic exact-size RGBA8 texture (mip_levels = 1)
assets::TextureData make_sized_rgba8_texture(uint32_t width, uint32_t height, uint8_t seed) {
    assets::TextureData tex{};
    tex.width = width;
    tex.height = height;
    tex.mip_levels = 1u;
    tex.srgb = true;
    tex.format = assets::TextureFormat::RGBA8;
    tex.rgba8.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t off = (static_cast<size_t>(y) * width + x) * 4u;
            tex.rgba8[off + 0] = static_cast<uint8_t>((x + seed * 31u) & 0xFFu);
            tex.rgba8[off + 1] = static_cast<uint8_t>((y + seed * 17u) & 0xFFu);
            tex.rgba8[off + 2] = static_cast<uint8_t>(((x ^ y) + seed * 53u) & 0xFFu);
            tex.rgba8[off + 3] = 255u;
        }
    }
    return tex;
}

uint64_t hash_mesh_data(const assets::MeshData& m) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto* vb = reinterpret_cast<const uint8_t*>(m.vertices.data());
    h = fnv1a_64(std::string_view(reinterpret_cast<const char*>(vb),
                                  m.vertices.size() * sizeof(assets::PackedVertex))) ^ (h * 1099511628211ULL);
    const auto* ib = reinterpret_cast<const uint8_t*>(m.indices.data());
    h = fnv1a_64(std::string_view(reinterpret_cast<const char*>(ib),
                                  m.indices.size() * sizeof(uint32_t))) ^ (h * 1099511628211ULL);
    return h;
}

uint64_t hash_texture_data(const assets::TextureData& t) noexcept {
    return fnv1a_64(std::string_view(reinterpret_cast<const char*>(t.rgba8.data()), t.rgba8.size()));
}

constexpr uint64_t kMiB = 1024ULL * 1024ULL;

} // namespace

STRATUM_TEST(rank13_residency_default_unlimited_no_eviction) {
    {
        assets::AssetRegistry reg;
        const assets::ResidencyBudgetConfig def_cfg = reg.residency_budget();
        STRATUM_EXPECT_FALSE(def_cfg.has_any_budget());
        STRATUM_EXPECT_EQ(def_cfg.cpu_soft_budget_bytes, 0ULL);
        STRATUM_EXPECT_EQ(def_cfg.cpu_hard_budget_bytes, 0ULL);
        STRATUM_EXPECT_EQ(def_cfg.gpu_soft_budget_bytes, 0ULL);
        STRATUM_EXPECT_EQ(def_cfg.gpu_hard_budget_bytes, 0ULL);

        auto m1 = reg.load_mesh("proc://cube");
        auto m2 = reg.load_mesh("proc://sphere");
        auto t1 = reg.load_texture("tex://checker", {}, true);
        STRATUM_EXPECT_TRUE(m1 && m2 && t1);

        const std::unordered_set<uint64_t> empty_refs;
        const auto enf = reg.enforce_residency_budget(10ULL, empty_refs);
        STRATUM_EXPECT_EQ(enf.evicted_meshes, 0u);
        STRATUM_EXPECT_EQ(enf.evicted_textures, 0u);

        const assets::ResidencyStats st = reg.residency_stats();
        STRATUM_EXPECT_EQ(st.resident_count, 3u);
        STRATUM_EXPECT_EQ(st.pinned_count, 0u);
        STRATUM_EXPECT_EQ(st.evictions_total, 0ULL);
        STRATUM_EXPECT_EQ(st.reloads_total, 0ULL);
        STRATUM_EXPECT_EQ(st.budget_overrun_frames, 0ULL);
        STRATUM_EXPECT_EQ(st.thrash_warnings, 0ULL);
        STRATUM_EXPECT_TRUE(st.cpu_used_bytes == reg.tracked_bytes());
        STRATUM_EXPECT_TRUE(st.gpu_used_bytes > 0ULL);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_residency_priority_pin_active_refs_and_soft_vs_hard_budget) {
    TempDirGuard tmp("prio_pin");
    {
        assets::AssetRegistry reg;

        // Same-frame load + touch regression check (frame 0 and frame 10):
        // First touch on the load frame MUST assign priority/distance/visible directly
        // rather than merging with default (1.0, 0.0, true)!
        const fs::path p_f0 = tmp.path / "same_frame_0.sttex";
        const fs::path p_f10 = tmp.path / "same_frame_10.sttex";
        STRATUM_EXPECT_TRUE(assets::save_sttex(p_f0, make_sized_rgba8_texture(64u, 64u, 11u)).has_value());
        STRATUM_EXPECT_TRUE(assets::save_sttex(p_f10, make_sized_rgba8_texture(64u, 64u, 12u)).has_value());
        {
            assets::AssetRegistry sf_reg;
            auto id_f0 = sf_reg.load_texture(p_f0.string(), {}, true);
            STRATUM_EXPECT_TRUE(id_f0.has_value());
            sf_reg.touch_asset(*id_f0, 0ULL, 0.25f, 150.0f, false, assets::AssetKind::Texture);
            auto r0 = sf_reg.residency_record(*id_f0, assets::AssetKind::Texture);
            STRATUM_EXPECT_TRUE(r0.has_value());
            STRATUM_EXPECT_NEAR(r0->priority, 0.25f, 1e-5f);
            STRATUM_EXPECT_NEAR(r0->distance, 150.0f, 1e-5f);
            STRATUM_EXPECT_FALSE(r0->visible);

            sf_reg.set_residency_frame(10ULL);
            auto id_f10 = sf_reg.load_texture(p_f10.string(), {}, true);
            STRATUM_EXPECT_TRUE(id_f10.has_value());
            sf_reg.touch_asset(*id_f10, 10ULL, 0.2f, 200.0f, false, assets::AssetKind::Texture);
            auto r10 = sf_reg.residency_record(*id_f10, assets::AssetKind::Texture);
            STRATUM_EXPECT_TRUE(r10.has_value());
            STRATUM_EXPECT_NEAR(r10->priority, 0.2f, 1e-5f);
            STRATUM_EXPECT_NEAR(r10->distance, 200.0f, 1e-5f);
            STRATUM_EXPECT_FALSE(r10->visible);

            // Second touch on the SAME frame 10 MUST keep stronger protection (max prio, min dist, vis ||)
            sf_reg.touch_asset(*id_f10, 10ULL, 1.5f, 5.0f, true, assets::AssetKind::Texture);
            auto r10_merged = sf_reg.residency_record(*id_f10, assets::AssetKind::Texture);
            STRATUM_EXPECT_TRUE(r10_merged.has_value());
            STRATUM_EXPECT_NEAR(r10_merged->priority, 1.5f, 1e-5f);
            STRATUM_EXPECT_NEAR(r10_merged->distance, 5.0f, 1e-5f);
            STRATUM_EXPECT_TRUE(r10_merged->visible);
        }

        // Create 6 distinct 1 MiB textures on disk so they are restreamable
        std::vector<uint64_t> ids;
        for (uint8_t i = 0; i < 6; ++i) {
            const fs::path p = tmp.path / std::format("tex_{}.sttex", i);
            STRATUM_EXPECT_TRUE(assets::save_sttex(p, make_sized_rgba8_texture(512u, 512u, i)).has_value());
            auto res = reg.load_texture(p.string(), {}, true);
            STRATUM_EXPECT_TRUE(res.has_value());
            ids.push_back(*res);
        }
        STRATUM_EXPECT_EQ(reg.residency_stats().cpu_used_bytes, 6ULL * kMiB);

        // Pin id[0] twice (nested pin), mark id[1] as actively referenced, retain id[2] via refcount
        reg.pin_asset(ids[0], assets::AssetKind::Texture);
        reg.pin_asset(ids[0], assets::AssetKind::Texture);
        STRATUM_EXPECT_TRUE(reg.is_asset_pinned(ids[0], assets::AssetKind::Texture));
        reg.unpin_asset(ids[0], assets::AssetKind::Texture);
        STRATUM_EXPECT_TRUE(reg.is_asset_pinned(ids[0], assets::AssetKind::Texture)); // still 1 pin!

        reg.retain_texture(ids[2]);

        // Give remaining unpinned unreferenced ids[3], ids[4], ids[5] distinct distance/priority/visibility:
        // id[3]: close (5m), high priority (2.0), visible -> highest score (KEEP longest)
        // id[4]: medium (40m), normal priority (1.0), visible -> middle score
        // id[5]: far (200m), low priority (0.3), invisible -> lowest score (EVICT FIRST)
        reg.touch_asset(ids[3], 10ULL, 2.0f, 5.0f, true, assets::AssetKind::Texture);
        reg.touch_asset(ids[4], 10ULL, 1.0f, 40.0f, true, assets::AssetKind::Texture);
        reg.touch_asset(ids[5], 10ULL, 0.3f, 200.0f, false, assets::AssetKind::Texture);

        // 1. Soft budget = 4 MiB, hard budget = 8 MiB, min_frames_before_evict = 3, max_evictions_per_frame = 1
        assets::ResidencyBudgetConfig cfg{};
        cfg.cpu_soft_budget_bytes = 4ULL * kMiB;
        cfg.cpu_hard_budget_bytes = 8ULL * kMiB;
        cfg.max_evictions_per_frame = 1u;
        cfg.min_frames_before_evict = 3u;
        reg.set_residency_budget(cfg);

        const std::unordered_set<uint64_t> active_refs = {ids[1]};
        std::vector<uint64_t> evicted_order;
        auto cb = [&](uint64_t aid, assets::AssetKind) { evicted_order.push_back(aid); };

        // Frame 11: age = 1 < min_frames_before_evict (3) -> soft budget MUST respect grace period!
        auto r11 = reg.enforce_residency_budget(11ULL, active_refs, cb);
        STRATUM_EXPECT_EQ(r11.evicted_textures, 0u);
        STRATUM_EXPECT_TRUE(evicted_order.empty());

        // Frame 13: age = 3 >= 3 -> soft budget evicts at most max_evictions_per_frame = 1 (id[5] first!)
        auto r13 = reg.enforce_residency_budget(13ULL, active_refs, cb);
        STRATUM_EXPECT_EQ(r13.evicted_textures, 1u);
        STRATUM_EXPECT_EQ(evicted_order.size(), 1u);
        STRATUM_EXPECT_EQ(evicted_order[0], ids[5]);
        STRATUM_EXPECT_EQ(reg.get_texture(ids[5]), nullptr);
        STRATUM_EXPECT_NE(reg.get_texture(ids[4]), nullptr);

        // Frame 14: next soft eviction picks id[4], leaving 4 MiB (<= soft budget 4 MiB)
        auto r14 = reg.enforce_residency_budget(14ULL, active_refs, cb);
        STRATUM_EXPECT_EQ(r14.evicted_textures, 1u);
        STRATUM_EXPECT_EQ(evicted_order[1], ids[4]);
        STRATUM_EXPECT_EQ(reg.residency_stats().cpu_used_bytes, 4ULL * kMiB);

        // 2. Drop hard budget to 2 MiB: 3 MiB are protected (pinned id[0] + active id[1] + retained id[2]),
        //    so id[3] MUST evict immediately (bypassing grace window), while pinned/active/retained NEVER evict,
        //    and budget_overrun_frames increments cleanly!
        cfg.cpu_soft_budget_bytes = 2ULL * kMiB;
        cfg.cpu_hard_budget_bytes = 2ULL * kMiB;
        cfg.min_frames_before_evict = 50u;
        reg.set_residency_budget(cfg);

        const uint64_t overruns_before = reg.residency_stats().budget_overrun_frames;
        auto r15 = reg.enforce_residency_budget(15ULL, active_refs, cb);
        STRATUM_EXPECT_EQ(r15.evicted_textures, 1u);
        STRATUM_EXPECT_EQ(evicted_order[2], ids[3]);
        STRATUM_EXPECT_TRUE(r15.over_hard_budget_after);
        STRATUM_EXPECT_EQ(reg.residency_stats().budget_overrun_frames, overruns_before + 1ULL);

        // Pinned, actively referenced, and ref-counted assets MUST all remain resident!
        STRATUM_EXPECT_NE(reg.get_texture(ids[0]), nullptr);
        STRATUM_EXPECT_NE(reg.get_texture(ids[1]), nullptr);
        STRATUM_EXPECT_NE(reg.get_texture(ids[2]), nullptr);
        STRATUM_EXPECT_EQ(reg.residency_record(ids[0], assets::AssetKind::Texture)->state,
                          assets::ResidencyState::Pinned);

        // Unpinning id[0] (2nd unpin -> pin_count == 0) allows it to evict on next enforce
        reg.unpin_asset(ids[0], assets::AssetKind::Texture);
        STRATUM_EXPECT_FALSE(reg.is_asset_pinned(ids[0], assets::AssetKind::Texture));
        auto r16 = reg.enforce_residency_budget(16ULL, active_refs, cb);
        STRATUM_EXPECT_EQ(r16.evicted_textures, 1u);
        STRATUM_EXPECT_EQ(reg.get_texture(ids[0]), nullptr);
        STRATUM_EXPECT_EQ(reg.residency_stats().cpu_used_bytes, 2ULL * kMiB);
        STRATUM_EXPECT_FALSE(r16.over_hard_budget_after);

        reg.release_texture(ids[2]);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_residency_tight_8mib_budget_32mib_world_partition_streaming) {
    TempDirGuard tmp("wp_8mib_32mib");
    {
        // Build 8 world-partition cells along X (spacing 64m), each with a unique ~2 MiB mesh
        // + unique 2 MiB texture => 32 MiB total asset dataset!
        constexpr uint32_t kNumCells = 8u;
        scene::WorldPartitionManifest manifest{};
        manifest.name = "ResidencyTightBudgetWorld";
        manifest.grid.cell_size_m = 64.0f;
        manifest.grid.load_radius_m = 20.0f;
        manifest.grid.unload_radius_m = 28.0f;
        manifest.grid.hlod_radius_m = 0.0f;
        manifest.grid.max_commits_per_frame = 4u;

        std::vector<fs::path> mesh_paths(kNumCells);
        std::vector<fs::path> tex_paths(kNumCells);
        uint64_t total_dataset_bytes = 0ULL;

        for (uint32_t c = 0; c < kNumCells; ++c) {
            const fs::path cell_dir = tmp.path / std::format("cell_{}", c);
            mesh_paths[c] = cell_dir / std::format("mesh_{}.stmesh", c);
            tex_paths[c] = cell_dir / std::format("tex_{}.sttex", c);

            const assets::MeshData md = make_sized_mesh_2mib(c + 1u);
            const assets::TextureData td = make_sized_rgba8_texture(1024u, 512u, static_cast<uint8_t>(c + 1u));
            total_dataset_bytes += static_cast<uint64_t>(md.vertices.size()) * sizeof(assets::PackedVertex) +
                                   static_cast<uint64_t>(md.indices.size()) * sizeof(uint32_t) +
                                   td.cpu_byte_size();

            STRATUM_EXPECT_TRUE(assets::save_stmesh(mesh_paths[c], md).has_value());
            STRATUM_EXPECT_TRUE(assets::save_sttex(tex_paths[c], td).has_value());

            const float cx = static_cast<float>(c) * 64.0f + 32.0f;
            scene::SceneDocument cell_doc{};
            cell_doc.schema_version = scene::kCurrentSceneSchemaVersion;
            cell_doc.name = std::format("Cell_{}", c);
            scene::SceneEntity ent{};
            ent.name = std::format("Landmark_{}", c);
            ent.pos = Float3{cx, 0.0f, 32.0f};
            ent.mesh = std::format("mesh_{}.stmesh", c);
            scene::SceneMaterial smat{};
            smat.albedo_tex = std::format("tex_{}.sttex", c);
            smat.roughness = 0.5f;
            ent.material = smat;
            cell_doc.entities.push_back(std::move(ent));
            const fs::path cell_scene_path = cell_dir / std::format("cell_{}.stscene", c);
            STRATUM_EXPECT_TRUE(scene::save_stscene(cell_scene_path, cell_doc).has_value());

            scene::WorldCellDesc cd{};
            cd.coord = scene::GridCoord{static_cast<int32_t>(c), 0};
            cd.scene_path = std::format("cell_{0}/cell_{0}.stscene", c);
            manifest.cells.push_back(std::move(cd));
        }

        // Confirm total dataset is ~32 MiB (>= 31 MiB)
        STRATUM_EXPECT_TRUE(total_dataset_bytes >= 31ULL * kMiB);

        // Also create a 1 MiB pinned hero texture that MUST NEVER be evicted!
        const fs::path pinned_tex_path = tmp.path / "hero_pinned.sttex";
        STRATUM_EXPECT_TRUE(
            assets::save_sttex(pinned_tex_path, make_sized_rgba8_texture(512u, 512u, 99u)).has_value());

        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;
        JobSystem jobs(2u);

        auto pinned_res = assets.load_texture(pinned_tex_path.string(), {}, true);
        STRATUM_EXPECT_TRUE(pinned_res.has_value());
        const uint64_t pinned_id = *pinned_res;
        assets.pin_asset(pinned_id, assets::AssetKind::Texture);

        // Configure tight 8 MiB hard budget (6 MiB soft) across both CPU & GPU
        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.cpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.gpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.gpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.max_evictions_per_frame = 4u;
        bcfg.min_frames_before_evict = 1u;
        bcfg.thrash_window_frames = 8u;
        assets.set_residency_budget(bcfg);

        uint32_t callback_evictions = 0u;
        runtime::WorldStreamerCallbacks cbs{};
        cbs.on_residency_evict = [&](uint64_t, assets::AssetKind) { ++callback_evictions; };

        runtime::WorldStreamerConfig scfg{};
        scfg.auto_evict_on_unload = true;
        scfg.deterministic_sync = true;

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init(manifest, tmp.path, world, assets, &physics, &emap, &jobs, cbs, scfg).has_value());

        // Stream across all 8 cells (32 MiB total!) under the strict 8 MiB hard budget
        uint64_t cell0_mesh_id = 0ULL;
        uint64_t cell0_tex_id = 0ULL;
        uint64_t cell0_mesh_hash = 0ULL;
        uint64_t cell0_tex_hash = 0ULL;

        for (uint32_t c = 0; c < kNumCells; ++c) {
            const float cx = static_cast<float>(c) * 64.0f + 32.0f;
            STRATUM_EXPECT_TRUE(streamer.update(Vec3(cx, 1.0f, 32.0f)).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{static_cast<int32_t>(c), 0}),
                              runtime::CellStreamState::Loaded);

            const assets::ResidencyStats rs = assets.residency_stats();
            // STRICT hard budget invariant at EVERY step!
            STRATUM_EXPECT_TRUE(rs.cpu_used_bytes <= 8ULL * kMiB);
            STRATUM_EXPECT_TRUE(rs.gpu_used_bytes <= 8ULL * kMiB);
            STRATUM_EXPECT_EQ(rs.budget_overrun_frames, 0ULL);

            // Pinned asset MUST NEVER be evicted!
            STRATUM_EXPECT_NE(assets.get_texture(pinned_id), nullptr);
            STRATUM_EXPECT_EQ(assets.residency_record(pinned_id, assets::AssetKind::Texture)->state,
                              assets::ResidencyState::Pinned);

            // Active cell's entity mesh & texture MUST remain resident!
            const auto ents = streamer.cell_entities(scene::GridCoord{static_cast<int32_t>(c), 0});
            STRATUM_EXPECT_FALSE(ents.empty());
            if (!ents.empty()) {
                const auto* mr = world.get<ecs::MeshRendererComponent>(ents[0]);
                const auto* mc = world.get<ecs::MaterialComponent>(ents[0]);
                STRATUM_EXPECT_TRUE(mr != nullptr && mc != nullptr);
                if (mr && mc) {
                    STRATUM_EXPECT_NE(assets.get_mesh(mr->mesh_asset_id), nullptr);
                    STRATUM_EXPECT_NE(assets.get_texture(mc->albedo_tex_id), nullptr);

                    if (c == 0u) {
                        cell0_mesh_id = mr->mesh_asset_id;
                        cell0_tex_id = mc->albedo_tex_id;
                        cell0_mesh_hash = hash_mesh_data(*assets.get_mesh(cell0_mesh_id));
                        cell0_tex_hash = hash_texture_data(*assets.get_texture(cell0_tex_id));
                    }
                }
            }
        }

        const assets::ResidencyStats mid_stats = assets.residency_stats();
        STRATUM_EXPECT_TRUE(mid_stats.evictions_total >= 12ULL);
        STRATUM_EXPECT_TRUE(callback_evictions >= 12u);
        // Cell 0 (farthest) MUST have been evicted while at Cell 7
        STRATUM_EXPECT_EQ(assets.get_mesh(cell0_mesh_id), nullptr);
        STRATUM_EXPECT_EQ(assets.get_texture(cell0_tex_id), nullptr);

        // Re-approach Cell 0 -> MUST seamlessly re-stream with bit-identical content and reloads_total > 0!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(32.0f, 1.0f, 32.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        const assets::MeshData* reloaded_m0 = assets.get_mesh(cell0_mesh_id);
        const assets::TextureData* reloaded_t0 = assets.get_texture(cell0_tex_id);
        STRATUM_EXPECT_TRUE(reloaded_m0 != nullptr && reloaded_t0 != nullptr);
        STRATUM_EXPECT_EQ(hash_mesh_data(*reloaded_m0), cell0_mesh_hash);
        STRATUM_EXPECT_EQ(hash_texture_data(*reloaded_t0), cell0_tex_hash);

        const assets::ResidencyStats final_stats = assets.residency_stats();
        STRATUM_EXPECT_TRUE(final_stats.reloads_total >= 2ULL);
        STRATUM_EXPECT_TRUE(final_stats.cpu_used_bytes <= 8ULL * kMiB);
        STRATUM_EXPECT_TRUE(final_stats.gpu_used_bytes <= 8ULL * kMiB);

        // Also test direct on-demand ensure_mesh_resident / ensure_texture_resident on evicted cell 4
        const auto cell4_mid = assets::AssetRegistry::compute_asset_id(
            fs::weakly_canonical(mesh_paths[4]).generic_string());
        STRATUM_EXPECT_EQ(assets.get_mesh(cell4_mid), nullptr);
        auto restreamed = assets.ensure_mesh_resident(cell4_mid);
        STRATUM_EXPECT_TRUE(restreamed.has_value());
        STRATUM_EXPECT_EQ(*restreamed, cell4_mid);
        STRATUM_EXPECT_NE(assets.get_mesh(cell4_mid), nullptr);

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_residency_thrash_detection_window) {
    TempDirGuard tmp("thrash");
    {
        assets::AssetRegistry reg;
        const fs::path p = tmp.path / "oscillate.sttex";
        STRATUM_EXPECT_TRUE(assets::save_sttex(p, make_sized_rgba8_texture(512u, 512u, 7u)).has_value());

        assets::ResidencyBudgetConfig cfg{};
        cfg.cpu_soft_budget_bytes = 512ULL * 1024ULL;
        cfg.cpu_hard_budget_bytes = 512ULL * 1024ULL; // 512 KiB < 1 MiB texture -> forces eviction
        cfg.min_frames_before_evict = 0u;
        cfg.thrash_window_frames = 20u;
        reg.set_residency_budget(cfg);

        const std::unordered_set<uint64_t> empty_refs;

        // Initial load at frame 10
        reg.set_residency_frame(10ULL);
        auto id_res = reg.load_texture(p.string(), {}, true);
        STRATUM_EXPECT_TRUE(id_res.has_value());
        const uint64_t tid = *id_res;
        STRATUM_EXPECT_EQ(reg.residency_stats().thrash_warnings, 0ULL);

        // Evict at frame 12 -> reload at frame 16 (delta = 4 <= 20) => thrash warning #1!
        (void)reg.enforce_residency_budget(12ULL, empty_refs);
        STRATUM_EXPECT_EQ(reg.get_texture(tid), nullptr);
        reg.set_residency_frame(16ULL);
        STRATUM_EXPECT_TRUE(reg.ensure_texture_resident(tid).has_value());
        STRATUM_EXPECT_EQ(reg.residency_stats().reloads_total, 1ULL);
        STRATUM_EXPECT_EQ(reg.residency_stats().thrash_warnings, 1ULL);

        // Evict at frame 18 -> reload at frame 22 (delta = 4 <= 20) => thrash warning #2!
        (void)reg.enforce_residency_budget(18ULL, empty_refs);
        reg.set_residency_frame(22ULL);
        STRATUM_EXPECT_TRUE(reg.ensure_texture_resident(tid).has_value());
        STRATUM_EXPECT_EQ(reg.residency_stats().reloads_total, 2ULL);
        STRATUM_EXPECT_EQ(reg.residency_stats().thrash_warnings, 2ULL);

        // Evict at frame 24 -> wait until frame 100 (delta = 76 > 20) -> reload => NO new thrash warning!
        (void)reg.enforce_residency_budget(24ULL, empty_refs);
        reg.set_residency_frame(100ULL);
        STRATUM_EXPECT_TRUE(reg.ensure_texture_resident(tid).has_value());
        STRATUM_EXPECT_EQ(reg.residency_stats().reloads_total, 3ULL);
        STRATUM_EXPECT_EQ(reg.residency_stats().thrash_warnings, 2ULL);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_residency_async_load_concurrency_queue_and_streaming_states) {
    TempDirGuard tmp("async_cap");
    {
        assets::AssetRegistry reg;
        core::JobSystem jobs(2u);

        assets::ResidencyBudgetConfig cfg{};
        cfg.max_async_loads_in_flight = 2u;
        reg.set_residency_budget(cfg);

        std::vector<fs::path> paths;
        for (uint8_t i = 0; i < 6; ++i) {
            const fs::path p = tmp.path / std::format("async_tex_{}.sttex", i);
            STRATUM_EXPECT_TRUE(assets::save_sttex(p, make_sized_rgba8_texture(128u, 128u, i)).has_value());
            paths.push_back(p);
        }

        std::vector<assets::AsyncLoadHandle> handles;
        for (const fs::path& p : paths) {
            handles.push_back(reg.load_texture_async(jobs, p.string(), {}, true));
            // Space submissions so early workers finish before subsequent calls:
            // uncommitted completed_queue loads MUST still count against max_async_loads_in_flight!
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        // Strictly at most 2 may be Streaming (uncommitted) and 4 MUST remain Queued until pumped!
        const assets::ResidencyStats mid = reg.residency_stats();
        STRATUM_EXPECT_EQ(mid.streaming_count, 2u);
        STRATUM_EXPECT_EQ(mid.queued_count, 4u);

        reg.wait_async_loads(jobs);

        for (const auto& h : handles) {
            STRATUM_EXPECT_EQ(reg.async_state(h), assets::AsyncLoadState::Ready);
            STRATUM_EXPECT_TRUE(reg.async_result(h).has_value());
        }
        const assets::ResidencyStats done = reg.residency_stats();
        STRATUM_EXPECT_EQ(done.queued_count, 0u);
        STRATUM_EXPECT_EQ(done.streaming_count, 0u);
        STRATUM_EXPECT_EQ(done.resident_count, 6u);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_residency_multithreaded_tsan_stress) {
    TempDirGuard tmp("tsan_stress");
    {
        assets::AssetRegistry reg;
        std::vector<uint64_t> ids;
        for (uint8_t i = 0; i < 12; ++i) {
            const fs::path p = tmp.path / std::format("mt_{}.sttex", i);
            STRATUM_EXPECT_TRUE(assets::save_sttex(p, make_sized_rgba8_texture(256u, 256u, i)).has_value());
            auto res = reg.load_texture(p.string(), {}, true);
            STRATUM_EXPECT_TRUE(res.has_value());
            ids.push_back(*res);
        }

        assets::ResidencyBudgetConfig cfg{};
        cfg.cpu_soft_budget_bytes = 1ULL * kMiB;
        cfg.cpu_hard_budget_bytes = 2ULL * kMiB;
        cfg.min_frames_before_evict = 0u;
        cfg.thrash_window_frames = 10u;
        reg.set_residency_budget(cfg);

        // Pin first 2 assets permanently while threads hammer touch/stats/record/gpu_bytes
        reg.pin_asset(ids[0], assets::AssetKind::Texture);
        reg.pin_asset(ids[1], assets::AssetKind::Texture);

        std::atomic<bool> stop{false};
        std::vector<std::thread> workers;
        for (uint32_t t = 0; t < 4u; ++t) {
            workers.emplace_back([&, t]() {
                uint64_t iter = 0ULL;
                while (!stop.load(std::memory_order_acquire)) {
                    const uint64_t aid = ids[(iter + t) % ids.size()];
                    reg.touch_asset(aid, iter + 1ULL, 1.0f + static_cast<float>(t),
                                    static_cast<float>((iter * 7ULL) % 100ULL), (iter & 1ULL) == 0ULL,
                                    assets::AssetKind::Texture);
                    if ((iter % 8ULL) == 0ULL) {
                        const auto st = reg.residency_stats();
                        (void)st.resident_count;
                        const auto rec = reg.residency_record(aid, assets::AssetKind::Texture);
                        (void)rec;
                    }
                    if ((iter % 16ULL) == 0ULL) {
                        reg.pin_asset(ids[2], assets::AssetKind::Texture);
                        reg.unpin_asset(ids[2], assets::AssetKind::Texture);
                    }
                    ++iter;
                }
            });
        }

        // Main thread repeatedly enforces budgets & re-streams evicted textures concurrently
        const std::unordered_set<uint64_t> active_refs = {ids[3]};
        for (uint64_t f = 1ULL; f <= 40ULL; ++f) {
            (void)reg.enforce_residency_budget(f, active_refs);
            const uint64_t reload_id = ids[4u + (f % 8u)];
            (void)reg.ensure_texture_resident(reload_id);
        }

        stop.store(true, std::memory_order_release);
        for (auto& w : workers) {
            w.join();
        }

        // Pinned & active assets MUST still be intact after concurrent stress!
        STRATUM_EXPECT_NE(reg.get_texture(ids[0]), nullptr);
        STRATUM_EXPECT_NE(reg.get_texture(ids[1]), nullptr);
        STRATUM_EXPECT_NE(reg.get_texture(ids[3]), nullptr);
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
