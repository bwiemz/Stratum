#include "stratum/assets/residency_manager.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace stratum;

namespace {

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const std::filesystem::path base(STRATUM_BINARY_DIR);
#else
        const std::filesystem::path base = std::filesystem::current_path(ec);
#endif
        dir = base / ("tmp_frame_dbg_cpu_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::string read_file_text(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void busy_spin_us(uint64_t us) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (std::chrono::steady_clock::now() < end) {
        std::this_thread::yield();
    }
}

} // namespace

STRATUM_TEST(cpu_flame_graph_hierarchy_and_raw_frame) {
    core::Profiler::shutdown();
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("MainThread");

    core::Profiler::begin_frame();
    {
        STRATUM_PROFILE_CAT("FrameRoot", "core");
        busy_spin_us(40);
        {
            STRATUM_PROFILE_CAT("PhysicsStep", "physics");
            busy_spin_us(60);
            {
                STRATUM_PROFILE_CAT("Broadphase", "physics");
                busy_spin_us(30);
            }
        }
        {
            STRATUM_PROFILE_CAT("RenderRecord", "render");
            busy_spin_us(50);
        }
    }

    // Spawn a worker thread producing its own nested hierarchy on the same frame
    std::thread worker([]() {
        core::Profiler::set_thread_name("WorkerJob");
        STRATUM_PROFILE_CAT("JobBatch", "core");
        busy_spin_us(40);
        {
            STRATUM_PROFILE_CAT("SkinningTask", "anim");
            busy_spin_us(30);
        }
    });
    worker.join();
    core::Profiler::end_frame();

    const core::ProfilerRawFrame raw = core::Profiler::snapshot_raw_frame(0u);
    STRATUM_EXPECT_EQ(raw.frame_index, 1ULL);
    STRATUM_EXPECT_TRUE(raw.cpu_events.size() >= 6u);

    const std::vector<core::FrameDebugCpuNode> roots =
        core::build_cpu_flame_graph(raw.cpu_events, raw.thread_names, raw.start_ns);
    STRATUM_EXPECT_TRUE(roots.size() >= 2u);

    const core::FrameDebugCpuNode* frame_root = nullptr;
    const core::FrameDebugCpuNode* job_root = nullptr;
    for (const auto& r : roots) {
        if (r.name == "FrameRoot") frame_root = &r;
        if (r.name == "JobBatch") job_root = &r;
    }
    STRATUM_EXPECT_TRUE(frame_root != nullptr);
    STRATUM_EXPECT_TRUE(job_root != nullptr);
    if (frame_root) {
        STRATUM_EXPECT_EQ(frame_root->thread_name, std::string("MainThread"));
        STRATUM_EXPECT_EQ(frame_root->depth, 0u);
        STRATUM_EXPECT_EQ(frame_root->children.size(), 2u);
        STRATUM_EXPECT_TRUE(frame_root->inclusive_ms >= frame_root->self_ms);
        STRATUM_EXPECT_TRUE(frame_root->end_us >= frame_root->start_us);

        const core::FrameDebugCpuNode* phys = nullptr;
        for (const auto& c : frame_root->children) {
            if (c.name == "PhysicsStep") phys = &c;
        }
        STRATUM_EXPECT_TRUE(phys != nullptr);
        if (phys) {
            STRATUM_EXPECT_EQ(phys->depth, 1u);
            STRATUM_EXPECT_EQ(phys->children.size(), 1u);
            STRATUM_EXPECT_EQ(phys->children[0].name, std::string("Broadphase"));
            STRATUM_EXPECT_EQ(phys->children[0].depth, 2u);
            STRATUM_EXPECT_TRUE(phys->inclusive_ms >= phys->children[0].inclusive_ms);
        }
    }
    if (job_root) {
        STRATUM_EXPECT_EQ(job_root->thread_name, std::string("WorkerJob"));
        STRATUM_EXPECT_EQ(job_root->children.size(), 1u);
        STRATUM_EXPECT_EQ(job_root->children[0].name, std::string("SkinningTask"));
    }

    core::Profiler::shutdown();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(memory_snapshot_residency_and_leak_diff) {
    core::Profiler::shutdown();

    const core::MemoryDebugSnapshot before = core::capture_cpu_memory_snapshot("before_churn", 10u);
    STRATUM_EXPECT_EQ(before.cpu_tags.size(), static_cast<size_t>(MemoryTag::Count));
    STRATUM_EXPECT_EQ(before.cpu_total_live_bytes, 0ULL);
    STRATUM_EXPECT_TRUE(before.process.rss_bytes > 0ULL);

    // Allocate tagged CPU blocks across two subsystems to simulate real growth / leak
    void* leak_a = tracked_alloc(4096u, 64u, MemoryTag::Render);
    void* leak_b = tracked_alloc(8192u, 64u, MemoryTag::Assets);

    core::MemoryDebugSnapshot during = core::capture_cpu_memory_snapshot("during_churn", 11u);
    // Attach simulated GPU categories + AssetResidencyManager records
    during.gpu_available = true;
    during.gpu_name = "VirtualGPU";
    during.gpu_tracked_used_bytes = 2ULL * 1024ULL * 1024ULL;
    during.gpu_tracked_allocated_bytes = 4ULL * 1024ULL * 1024ULL;
    during.gpu_categories.push_back(core::GpuMemoryCategoryStats{
        core::GpuMemoryCategory::Textures, "Textures", 2ULL * 1024ULL * 1024ULL, 2ULL * 1024ULL * 1024ULL, 3u
    });

    assets::AssetResidencyManager res_mgr;
    assets::ResidencyBudgetConfig bcfg{};
    bcfg.cpu_soft_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    bcfg.cpu_hard_budget_bytes = 32ULL * 1024ULL * 1024ULL;
    bcfg.gpu_soft_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    bcfg.gpu_hard_budget_bytes = 128ULL * 1024ULL * 1024ULL;
    res_mgr.set_budget(bcfg);
    assets::AssetSourceDesc s1{assets::AssetKind::Mesh, "hero.stmesh", {}, false, true};
    assets::AssetSourceDesc s2{assets::AssetKind::Texture, "albedo.sttex", {}, true, true};
    res_mgr.on_resident(101u, assets::AssetKind::Mesh, 512u * 1024u, 1024u * 1024u, &s1);
    res_mgr.on_resident(202u, assets::AssetKind::Texture, 256u * 1024u, 4096u * 1024u, &s2);
    res_mgr.pin(101u, assets::AssetKind::Mesh);
    during.residency = res_mgr.debug_memory_info(8u);

    STRATUM_EXPECT_EQ(during.residency.resident_count, 2u);
    STRATUM_EXPECT_EQ(during.residency.pinned_count, 1u);
    STRATUM_EXPECT_EQ(during.residency.top_assets.size(), 2u);
    // Sorted descending by cpu+gpu bytes: Texture (4.25MB) before Mesh (1.5MB)
    STRATUM_EXPECT_EQ(during.residency.top_assets[0].uri, std::string("albedo.sttex"));
    STRATUM_EXPECT_EQ(during.residency.top_assets[1].uri, std::string("hero.stmesh"));

    const core::MemoryDiffReport growth_diff = core::diff_memory_snapshots(before, during);
    STRATUM_EXPECT_TRUE(growth_diff.has_growth());
    STRATUM_EXPECT_EQ(growth_diff.cpu_total_delta_bytes, static_cast<int64_t>(4096u + 8192u));
    STRATUM_EXPECT_EQ(growth_diff.gpu_used_delta_bytes, static_cast<int64_t>(2ULL * 1024ULL * 1024ULL));

    bool saw_render_delta = false;
    bool saw_assets_delta = false;
    for (const auto& d : growth_diff.cpu_tag_deltas) {
        if (d.name == "Render") {
            STRATUM_EXPECT_EQ(d.delta_bytes, 4096);
            saw_render_delta = true;
        }
        if (d.name == "Assets") {
            STRATUM_EXPECT_EQ(d.delta_bytes, 8192);
            saw_assets_delta = true;
        }
    }
    STRATUM_EXPECT_TRUE(saw_render_delta);
    STRATUM_EXPECT_TRUE(saw_assets_delta);

    bool saw_gpu_tex_leak = false;
    for (const auto& s : growth_diff.suspected_leaks) {
        if (s == "GPU:Textures") saw_gpu_tex_leak = true;
    }
    STRATUM_EXPECT_TRUE(saw_gpu_tex_leak);

    // JSON serialization round-trip validation
    const std::string snap_json = core::memory_snapshot_to_json(during);
    auto snap_parsed = scene::parse_json(snap_json);
    STRATUM_EXPECT_TRUE(snap_parsed.has_value() && snap_parsed->is_object());
    if (snap_parsed) {
        STRATUM_EXPECT_EQ(snap_parsed->find("cpu_total_live_bytes")->number_val, 12288.0);
        STRATUM_EXPECT_TRUE(snap_parsed->find("gpu")->find("available")->bool_val);
        STRATUM_EXPECT_EQ(snap_parsed->find("residency")->find("top_assets")->array_val.size(), 2u);
    }

    const std::string diff_json = core::memory_diff_to_json(growth_diff);
    auto diff_parsed = scene::parse_json(diff_json);
    STRATUM_EXPECT_TRUE(diff_parsed.has_value() && diff_parsed->is_object());
    if (diff_parsed) {
        STRATUM_EXPECT_TRUE(diff_parsed->find("has_growth")->bool_val);
        STRATUM_EXPECT_EQ(diff_parsed->find("cpu_total_delta_bytes")->number_val, 12288.0);
    }

    // Free tracked allocations -> diff against `before` MUST show zero net growth!
    tracked_free(leak_a, 4096u, MemoryTag::Render);
    tracked_free(leak_b, 8192u, MemoryTag::Assets);

    const core::MemoryDebugSnapshot after = core::capture_cpu_memory_snapshot("after_free", 12u);
    const core::MemoryDiffReport clean_diff = core::diff_memory_snapshots(before, after);
    STRATUM_EXPECT_FALSE(clean_diff.has_growth());
    STRATUM_EXPECT_EQ(clean_diff.cpu_total_delta_bytes, 0);
    STRATUM_EXPECT_TRUE(clean_diff.suspected_leaks.empty());
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(frame_capture_json_and_chrome_trace_export) {
    TempDirGuard tmp("codecs");

    core::FrameDebugCapture cap{};
    cap.frame_index = 42u;
    cap.fixed_tick = 120u;
    cap.cpu_frame_ms = 2.45;
    cap.gpu_frame_ms = 0.88;
    cap.backend = "vulkan";
    cap.gpu_name = "TestGPU";
    cap.width = 1280u;
    cap.height = 720u;
    cap.render_width = 1280u;
    cap.render_height = 720u;
    cap.total_unaliased_bytes = 16ULL * 1024ULL * 1024ULL;
    cap.total_aliased_bytes = 8ULL * 1024ULL * 1024ULL;
    cap.alias_savings_bytes = 8ULL * 1024ULL * 1024ULL;
    cap.total_barrier_batches = 2u;

    core::FrameDebugPass p0{};
    p0.pass_index = 0u;
    p0.declaration_index = 0u;
    p0.name = "Shadow";
    p0.stage = "Graphics";
    p0.writes = {"ShadowMap"};
    p0.draw_calls = 14u;
    p0.triangles = 8400u;
    p0.instances = 14u;
    p0.pipeline_binds = 1u;
    p0.gpu_ms = 0.25;
    p0.cpu_submit_ms = 0.12;
    p0.barriers.push_back(core::FrameDebugBarrier{
        "ShadowMap", true, "UNDEFINED", "DEPTH_ATTACHMENT",
        "TOP_OF_PIPE", "EARLY_FRAG_TESTS|LATE_FRAG_TESTS", "NONE", "DEPTH_WRITE"
    });
    cap.passes.push_back(std::move(p0));

    core::FrameDebugPass p1{};
    p1.pass_index = 1u;
    p1.declaration_index = 1u;
    p1.name = "PBR";
    p1.stage = "Graphics";
    p1.depends_on.assign(1u, 0u);
    p1.reads = {"ShadowMap"};
    p1.writes = {"HDR", "Depth"};
    p1.draw_calls = 24u;
    p1.triangles = 18200u;
    p1.instances = 24u;
    p1.pipeline_binds = 3u;
    p1.gpu_ms = 0.63;
    p1.cpu_submit_ms = 0.29;
    p1.barriers.push_back(core::FrameDebugBarrier{
        "ShadowMap", true, "DEPTH_ATTACHMENT", "SHADER_READ_ONLY",
        "LATE_FRAG_TESTS", "FRAGMENT_SHADER", "DEPTH_WRITE", "SAMPLED_READ"
    });
    cap.passes.push_back(std::move(p1));

    cap.resources.push_back(core::FrameDebugResource{
        "ShadowMap", true, "D32_SFLOAT", 2048u, 2048u, 1u, 1u, 1u, false, true, false, 0u, 1u,
        16ULL * 1024ULL * 1024ULL, 0ULL
    });
    cap.cpu_flame_roots.push_back(core::FrameDebugCpuNode{
        "StepFrame", "runtime", 1u, "Main", 0u, 0.0, 2450.0, 2.45, 0.45,
        {core::FrameDebugCpuNode{"GraphExecute", "render", 1u, "Main", 1u, 300.0, 2300.0, 2.00, 2.00, {}}}
    });
    cap.memory = core::capture_cpu_memory_snapshot("capture", 42u);
    cap.recompute_totals();

    STRATUM_EXPECT_EQ(cap.total_draw_calls, 38u);
    STRATUM_EXPECT_EQ(cap.total_triangles, 26600ULL);
    STRATUM_EXPECT_EQ(cap.total_pipeline_binds, 4u);

    const std::filesystem::path cap_path = tmp.dir / "capture.json";
    const std::filesystem::path trace_path = tmp.dir / "trace.json";
    STRATUM_EXPECT_TRUE(core::export_frame_debug_capture_json(cap_path, cap).has_value());
    STRATUM_EXPECT_TRUE(core::export_frame_debug_chrome_trace(trace_path, cap).has_value());

    // Deterministic output check: second serialization produces byte-identical JSON
    const std::string j1 = core::frame_debug_capture_to_json(cap);
    const std::string j2 = read_file_text(cap_path);
    STRATUM_EXPECT_EQ(j1, j2);

    auto jp = scene::parse_json(j2);
    STRATUM_EXPECT_TRUE(jp.has_value() && jp->is_object());
    if (jp) {
        STRATUM_EXPECT_EQ(jp->find("frame_index")->number_val, 42.0);
        STRATUM_EXPECT_EQ(jp->find("fixed_tick")->number_val, 120.0);
        STRATUM_EXPECT_EQ(jp->find("passes")->array_val.size(), 2u);
        STRATUM_EXPECT_EQ(jp->find("passes")->array_val[1].find("barriers")->array_val.size(), 1u);
        STRATUM_EXPECT_EQ(jp->find("resources")->array_val.size(), 1u);
        STRATUM_EXPECT_EQ(jp->find("cpu_flame_graph")->array_val.size(), 1u);
        STRATUM_EXPECT_TRUE(jp->find("memory")->is_object());
    }

    auto tp = scene::parse_json(read_file_text(trace_path));
    STRATUM_EXPECT_TRUE(tp.has_value() && tp->is_object());
    if (tp) {
        const auto* events = tp->find("traceEvents");
        STRATUM_EXPECT_TRUE(events && events->is_array() && events->array_val.size() >= 6u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(software_engine_runtime_frame_capture) {
    TempDirGuard tmp("sw_runtime");
    {
        runtime::EngineRuntime rt;
        runtime::RuntimeConfig cfg{};
        cfg.backend = rhi::RhiBackendKind::Software;
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.width = 160u;
        cfg.height = 120u;
        cfg.enable_audio = false;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        scene::SceneDocument doc{};
        doc.name = "CpuFrameDebugScene";
        scene::SceneCamera cam{};
        cam.name = "MainCam";
        cam.pos = {0.0f, 3.0f, 7.0f};
        cam.look_at = {0.0f, 0.5f, 0.0f};
        cam.primary = true;
        doc.cameras.push_back(cam);

        scene::SceneLight sun{};
        sun.name = "Sun";
        doc.lights.push_back(sun);

        scene::SceneEntity cube{};
        cube.name = "Crate";
        cube.pos = {0.0f, 0.5f, 0.0f};
        cube.mesh = "proc://cube";
        doc.entities.push_back(cube);

        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());

        core::FrameDebugCaptureOptions opts{};
        opts.capture_pass_previews = true;
        opts.pass_preview_dir = tmp.dir / "previews";
        opts.include_cpu_flame_graph = true;
        opts.include_memory_snapshot = true;

        auto cap_res = rt.capture_frame_debug(opts, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(cap_res.has_value());
        if (cap_res) {
            STRATUM_EXPECT_EQ(cap_res->backend, std::string("software"));
            STRATUM_EXPECT_FALSE(cap_res->passes.empty());
            STRATUM_EXPECT_TRUE(cap_res->total_draw_calls >= 1u);
            STRATUM_EXPECT_TRUE(cap_res->total_triangles >= 12u);
            STRATUM_EXPECT_FALSE(cap_res->cpu_flame_roots.empty());
            STRATUM_EXPECT_TRUE(cap_res->memory.process.rss_bytes > 0ULL);
            bool found_preview_png = false;
            for (const auto& p : cap_res->passes) {
                if (!p.preview_png_path.empty() && std::filesystem::exists(p.preview_png_path)) {
                    found_preview_png = true;
                }
            }
            STRATUM_EXPECT_TRUE(found_preview_png);
        }

        // Profiler MUST be left disabled after opt-in single-frame capture!
        STRATUM_EXPECT_FALSE(core::Profiler::is_enabled());
        rt.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(frame_debugger_adversarial_flame_memory_and_json_safety) {
    // 1. Adversarial build_cpu_flame_graph(): unsorted, overlapping, zero-duration, inverted, multi-thread, 6-deep nested
    std::vector<core::ProfileEventRecord> events = {
        {"DeepL5", "ecs",     10u, 5u, 1500ULL, 1600ULL, 100ULL, 1u},
        {"DeepL0", "runtime", 10u, 0u, 1000ULL, 5000ULL, 0ULL,   1u},
        {"DeepL2", "render",  10u, 2u, 1200ULL, 3000ULL, 0ULL,   1u},
        {"DeepL4", "ecs",     10u, 4u, 1400ULL, 2000ULL, 0ULL,   1u},
        {"DeepL1", "render",  10u, 1u, 1100ULL, 4000ULL, 0ULL,   1u},
        {"DeepL3", "render",  10u, 3u, 1300ULL, 2500ULL, 0ULL,   1u},
        {"ZeroDur", "cpu",    10u, 2u, 2600ULL, 2600ULL, 0ULL,   1u},
        {"Inverted", "cpu",   10u, 2u, 2900ULL, 2700ULL, 0ULL,   1u},
        {"OverlapA", "jobs",  20u, 0u, 1000ULL, 2200ULL, 0ULL,   1u},
        {"OverlapB", "jobs",  20u, 0u, 1800ULL, 3200ULL, 0ULL,   1u},
        {"WorkerRoot", "ai",  30u, 0u, 1050ULL, 1950ULL, 0ULL,   1u},
    };
    const std::unordered_map<uint32_t, std::string> tnames = {
        {10u, "Main\"Thread\\0"},
        {20u, "Worker\t1"},
    };

    const auto roots1 = core::build_cpu_flame_graph(events, tnames, 1000ULL);
    STRATUM_EXPECT_TRUE(roots1.size() >= 3u);

    // Verify invariants recursively: self_ms >= 0, inclusive_ms >= 0, end_us >= start_us, depth reaches 5
    uint32_t max_depth_seen = 0u;
    std::function<void(const core::FrameDebugCpuNode&)> check_node = [&](const core::FrameDebugCpuNode& n) {
        STRATUM_EXPECT_TRUE(n.self_ms >= 0.0);
        STRATUM_EXPECT_TRUE(n.inclusive_ms >= 0.0);
        STRATUM_EXPECT_TRUE(n.end_us >= n.start_us);
        max_depth_seen = std::max(max_depth_seen, n.depth);
        for (const auto& c : n.children) {
            check_node(c);
        }
    };
    for (const auto& r : roots1) check_node(r);
    STRATUM_EXPECT_EQ(max_depth_seen, 5u);

    // Determinism across reversed input order
    std::vector<core::ProfileEventRecord> rev = events;
    std::reverse(rev.begin(), rev.end());
    const auto roots2 = core::build_cpu_flame_graph(rev, tnames, 1000ULL);
    core::FrameDebugCapture c1{}, c2{};
    c1.cpu_flame_roots = roots1;
    c2.cpu_flame_roots = roots2;
    STRATUM_EXPECT_EQ(core::frame_debug_capture_to_json(c1), core::frame_debug_capture_to_json(c2));

    // 2. Adversarial diff_memory_snapshots(): tag additions, removals, shrinkage, growth, uint64_t overflow safety
    core::MemoryDebugSnapshot mb{};
    mb.label = "before";
    mb.cpu_total_live_bytes = std::numeric_limits<uint64_t>::max();
    mb.gpu_tracked_used_bytes = 0ULL;
    mb.cpu_tags.push_back(core::CpuMemoryTagEntry{MemoryTag::Core, "RemovedTag", 4096ULL, 4096ULL, 1ULL, 0ULL});
    mb.cpu_tags.push_back(core::CpuMemoryTagEntry{MemoryTag::ECS, "ShrunkTag", 8192ULL, 8192ULL, 2ULL, 0ULL});
    mb.cpu_tags.push_back(core::CpuMemoryTagEntry{MemoryTag::Render, "BigDrop", std::numeric_limits<uint64_t>::max(), 0ULL, 1ULL, 0ULL});
    mb.gpu_categories.push_back(core::GpuMemoryCategoryStats{core::GpuMemoryCategory::Meshes, "Meshes", 1024ULL, 1024ULL, 1ULL});

    core::MemoryDebugSnapshot ma{};
    ma.label = "after";
    ma.cpu_total_live_bytes = 0ULL;
    ma.gpu_tracked_used_bytes = std::numeric_limits<uint64_t>::max();
    ma.cpu_tags.push_back(core::CpuMemoryTagEntry{MemoryTag::ECS, "ShrunkTag", 2048ULL, 8192ULL, 2ULL, 1ULL});
    ma.cpu_tags.push_back(core::CpuMemoryTagEntry{MemoryTag::Render, "BigDrop", 0ULL, 0ULL, 1ULL, 1ULL});
    ma.cpu_tags.push_back(core::CpuMemoryTagEntry{MemoryTag::Audio, "AddedTag", 3072ULL, 3072ULL, 3ULL, 0ULL});
    ma.gpu_categories.push_back(core::GpuMemoryCategoryStats{core::GpuMemoryCategory::Textures, "Textures", 2048ULL, 2048ULL, 2ULL});

    const core::MemoryDiffReport mdiff = core::diff_memory_snapshots(mb, ma);
    STRATUM_EXPECT_EQ(mdiff.cpu_total_delta_bytes, -std::numeric_limits<int64_t>::max());
    STRATUM_EXPECT_EQ(mdiff.gpu_used_delta_bytes, std::numeric_limits<int64_t>::max());
    STRATUM_EXPECT_TRUE(mdiff.has_growth());

    bool saw_removed = false, saw_shrunk = false, saw_added = false, saw_big_drop = false;
    for (const auto& d : mdiff.cpu_tag_deltas) {
        if (d.name == "RemovedTag") { STRATUM_EXPECT_EQ(d.delta_bytes, -4096); saw_removed = true; }
        if (d.name == "ShrunkTag")  { STRATUM_EXPECT_EQ(d.delta_bytes, -6144); saw_shrunk = true; }
        if (d.name == "AddedTag")   { STRATUM_EXPECT_EQ(d.delta_bytes, 3072);  saw_added = true; }
        if (d.name == "BigDrop")    { STRATUM_EXPECT_EQ(d.delta_bytes, -std::numeric_limits<int64_t>::max()); saw_big_drop = true; }
    }
    STRATUM_EXPECT_TRUE(saw_removed && saw_shrunk && saw_added && saw_big_drop);

    bool saw_gpu_removed = false, saw_gpu_added = false;
    for (const auto& d : mdiff.gpu_category_deltas) {
        if (d.name == "Meshes")   { STRATUM_EXPECT_EQ(d.delta_bytes, -1024); saw_gpu_removed = true; }
        if (d.name == "Textures") { STRATUM_EXPECT_EQ(d.delta_bytes, 2048);  saw_gpu_added = true; }
    }
    STRATUM_EXPECT_TRUE(saw_gpu_removed && saw_gpu_added);

    // 3. JSON + Chrome Trace escaping (quotes, backslashes, \n, \t, \x01) + NaN/+Inf/-Inf float safety
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    core::FrameDebugCapture toxic{};
    toxic.frame_index = 7u;
    toxic.backend = "vulkan\"\\\n\t\x01test";
    toxic.gpu_name = "GPU \"Quoted\" \\Line\nTab\tCtrl\x01";
    toxic.cpu_frame_ms = qnan;
    toxic.gpu_frame_ms = pinf;
    toxic.memory.gpu_overall_fragmentation_pct = ninf;

    core::FrameDebugPass tp0{};
    tp0.pass_index = 0u;
    tp0.name = "Pass\"0\\\x01";
    tp0.stage = "Compute";
    tp0.gpu_ms = pinf;
    tp0.cpu_submit_ms = qnan;
    toxic.passes.push_back(tp0);

    core::FrameDebugPass tp1{};
    tp1.pass_index = 1u;
    tp1.name = "Pass\"1";
    tp1.stage = "Graphics";
    tp1.gpu_ms = 0.5;
    tp1.cpu_submit_ms = 0.25;
    toxic.passes.push_back(tp1);

    toxic.cpu_flame_roots.push_back(core::FrameDebugCpuNode{
        "Span\"\\\n\t\x01", "cat\"\x01", 1u, "Thr\"\x01", 0u, ninf, pinf, qnan, pinf, {}
    });

    const std::string cap_json = core::frame_debug_capture_to_json(toxic);
    auto cap_parsed = scene::parse_json(cap_json);
    STRATUM_EXPECT_TRUE(cap_parsed.has_value() && cap_parsed->is_object());

    const std::string trace_json = core::frame_debug_capture_to_chrome_trace_json(toxic);
    auto trace_parsed = scene::parse_json(trace_json);
    STRATUM_EXPECT_TRUE(trace_parsed.has_value() && trace_parsed->is_object());
    if (trace_parsed) {
        const auto* tevs = trace_parsed->find("traceEvents");
        STRATUM_EXPECT_TRUE(tevs && tevs->is_array());
        if (tevs) {
            bool saw_pass1_finite_ts = false;
            for (const auto& ev : tevs->array_val) {
                if (const auto* nm = ev.find("name"); nm && nm->string_val == "Pass\"1") {
                    const auto* ts = ev.find("ts");
                    const auto* dur = ev.find("dur");
                    STRATUM_EXPECT_TRUE(ts && ts->is_number() && std::isfinite(ts->number_val) && ts->number_val >= 1.0 && ts->number_val < 1000.0);
                    STRATUM_EXPECT_TRUE(dur && dur->is_number() && std::isfinite(dur->number_val) && dur->number_val >= 499.0);
                    saw_pass1_finite_ts = true;
                }
            }
            STRATUM_EXPECT_TRUE(saw_pass1_finite_ts);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cpu_runtime_rendered_frame_count_excludes_skipped_frames) {
    {
        runtime::EngineRuntime rt;
        runtime::RuntimeConfig cfg{};
        cfg.backend = rhi::RhiBackendKind::Software;
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.width = 64u;
        cfg.height = 36u;
        cfg.enable_audio = false;
        cfg.enable_ui = false;
        cfg.software_render_interval = 10u;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());
        STRATUM_EXPECT_EQ(rt.rendered_frame_count(), 0ULL);

        scene::SceneDocument doc{};
        doc.name = "RenderedFrameCountScene";
        scene::SceneCamera cam{};
        cam.name = "Cam";
        cam.pos = {0.0f, 2.0f, 5.0f};
        cam.look_at = {0.0f, 0.0f, 0.0f};
        doc.cameras.push_back(cam);
        scene::SceneEntity cube{};
        cube.name = "Cube";
        cube.mesh = "proc://cube";
        doc.entities.push_back(cube);
        STRATUM_EXPECT_EQ(rt.rendered_draw_calls(), 0u);
        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());

        // 12 steps at interval 10 draw only steps 0 and 10.
        for (uint32_t i = 0u; i < 12u; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_EQ(rt.rendered_frame_count(), 2ULL);
        STRATUM_EXPECT_TRUE(rt.rendered_draw_calls() >= 1u);
        rt.shutdown();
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
