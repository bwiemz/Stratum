#include "stratum/core/hash.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/scheduler.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace stratum;
using namespace stratum::ecs;

namespace {

struct SharedInputComp {
    float a = 1.0f;
    float b = 2.0f;
};

template <int Lane>
struct LaneComp {
    float value = 0.0f;
    uint32_t tag = 0u;
};

template <int Lane>
struct OutComp {
    float accum = 0.0f;
};

struct FinalAccComp {
    float total = 0.0f;
    uint32_t checksum = 0u;
};

struct CmdTagComp {
    uint32_t writer_id = 0u;
    uint32_t seq = 0u;
};

struct CmdTempComp {
    int32_t marker = 7;
};

template <int Lane>
void register_lane_system(SystemScheduler& sched,
                          std::mutex* tid_mutex,
                          std::set<std::thread::id>* seen_tids) {
    SystemBuilder builder("Lane_" + std::to_string(Lane), SystemPhase::FixedPostPhysics);
    builder.reads<SharedInputComp>();
    builder.writes<LaneComp<Lane>>();
    builder.execute([tid_mutex, seen_tids](SystemContext& ctx) {
            if (tid_mutex && seen_tids) {
                std::scoped_lock lk(*tid_mutex);
                seen_tids->insert(std::this_thread::get_id());
            }
            const float k = 1.0f + static_cast<float>(Lane) * 0.125f;
            ctx.world.each_chunk<const SharedInputComp, LaneComp<Lane>>(
                [&](std::span<Entity>,
                    std::span<const SharedInputComp> in_s,
                    std::span<LaneComp<Lane>> out_s) {
                    const size_t n = in_s.size();
                    for (size_t i = 0u; i < n; ++i) {
                        float v = in_s[i].a * k + in_s[i].b * ctx.dt;
                        // Deterministic transcendental work so multi-core speedup is measurable
                        v = v * 0.997f + std::sin(v * 0.01f + static_cast<float>(Lane));
                        out_s[i].value += v;
                        out_s[i].tag ^= (static_cast<uint32_t>(i) * 2654435761u + static_cast<uint32_t>(Lane));
                    }
                });
        });
    STRATUM_EXPECT_TRUE(sched.add_system(builder.build()).has_value());
}

template <int Lane>
void register_combine_system(SystemScheduler& sched) {
    constexpr int kPrev = (Lane + 7) % 8;
    SystemBuilder builder("Combine_" + std::to_string(Lane), SystemPhase::FixedPostPhysics);
    builder.reads<LaneComp<Lane>, LaneComp<kPrev>>();
    builder.writes<OutComp<Lane>>();
    builder.execute([](SystemContext& ctx) {
            ctx.world.each_chunk<const LaneComp<Lane>, const LaneComp<kPrev>, OutComp<Lane>>(
                [&](std::span<Entity>,
                    std::span<const LaneComp<Lane>> cur_s,
                    std::span<const LaneComp<kPrev>> prev_s,
                    std::span<OutComp<Lane>> out_s) {
                    const size_t n = out_s.size();
                    for (size_t i = 0u; i < n; ++i) {
                        out_s[i].accum += (cur_s[i].value * 0.5f) - (prev_s[i].value * 0.25f) +
                                          static_cast<float>((cur_s[i].tag ^ prev_s[i].tag) & 0xFFu) * 1e-3f;
                    }
                });
        });
    STRATUM_EXPECT_TRUE(sched.add_system(builder.build()).has_value());
}

uint64_t hash_benchmark_world(const World& world) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    world.each<const FinalAccComp>([&](Entity e, const FinalAccComp& f) {
        h = hash_combine(h, e.packed());
        h = hash_combine(h, static_cast<uint64_t>(std::bit_cast<uint32_t>(f.total)));
        h = hash_combine(h, static_cast<uint64_t>(f.checksum));
    });
    return h;
}

} // namespace

STRATUM_TEST(scheduler_cycle_detection_and_validation) {
    {
        SystemScheduler sched;

        // 1. Empty name / null execute_fn / duplicate rejected
        SystemDesc empty_name{};
        empty_name.execute_fn = [](SystemContext&) {};
        auto r_empty = sched.add_system(std::move(empty_name));
        STRATUM_EXPECT_FALSE(r_empty.has_value());
        STRATUM_EXPECT_EQ(r_empty.error().code, ErrorCode::InvalidArgument);

        SystemDesc null_fn{};
        null_fn.name = "NullFn";
        auto r_null = sched.add_system(std::move(null_fn));
        STRATUM_EXPECT_FALSE(r_null.has_value());
        STRATUM_EXPECT_EQ(r_null.error().code, ErrorCode::InvalidArgument);

        auto noop = [](SystemContext&) {};
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("ValidA", SystemPhase::FixedPrePhysics).execute(noop).build()).has_value());
        auto r_dup = sched.add_system(
            SystemBuilder("ValidA", SystemPhase::FixedPrePhysics).execute(noop).build());
        STRATUM_EXPECT_FALSE(r_dup.has_value());
        STRATUM_EXPECT_EQ(r_dup.error().code, ErrorCode::ValidationError);

        // Compile valid baseline
        auto base_rep = sched.build_schedule();
        STRATUM_EXPECT_TRUE(base_rep.has_value());

        // 2. Self-cycle detected with exact path "SelfLoop -> SelfLoop"
        {
            SystemScheduler cyc;
            STRATUM_EXPECT_TRUE(cyc.add_system(
                SystemBuilder("SelfLoop", SystemPhase::FixedPostPhysics)
                    .before("SelfLoop")
                    .execute(noop).build()).has_value());
            auto res = cyc.build_schedule();
            STRATUM_EXPECT_FALSE(res.has_value());
            STRATUM_EXPECT_EQ(res.error().code, ErrorCode::ValidationError);
            STRATUM_EXPECT_TRUE(res.error().message.find("SelfLoop -> SelfLoop") != std::string::npos);
        }

        // 3. 3-node cycle A -> B -> C -> A returns ValidationError naming exact cycle path
        {
            SystemScheduler cyc;
            STRATUM_EXPECT_TRUE(cyc.add_system(
                SystemBuilder("Alpha", SystemPhase::FixedPostPhysics)
                    .before("Beta")
                    .execute(noop).build()).has_value());
            STRATUM_EXPECT_TRUE(cyc.add_system(
                SystemBuilder("Beta", SystemPhase::FixedPostPhysics)
                    .before("Gamma")
                    .execute(noop).build()).has_value());
            STRATUM_EXPECT_TRUE(cyc.add_system(
                SystemBuilder("Gamma", SystemPhase::FixedPostPhysics)
                    .before("Alpha")
                    .execute(noop).build()).has_value());
            auto res = cyc.build_schedule();
            STRATUM_EXPECT_FALSE(res.has_value());
            STRATUM_EXPECT_EQ(res.error().code, ErrorCode::ValidationError);
            STRATUM_EXPECT_TRUE(res.error().message.find("Alpha -> Beta -> Gamma -> Alpha") != std::string::npos);
        }

        // 4. Unknown dependency target rejected
        {
            SystemScheduler unk;
            STRATUM_EXPECT_TRUE(unk.add_system(
                SystemBuilder("Orphan", SystemPhase::FixedPostPhysics)
                    .after("DoesNotExist")
                    .execute(noop).build()).has_value());
            auto res = unk.build_schedule();
            STRATUM_EXPECT_FALSE(res.has_value());
            STRATUM_EXPECT_EQ(res.error().code, ErrorCode::ValidationError);
        }

        // 5. Cross-phase inversion rejected cleanly
        {
            SystemScheduler xp;
            STRATUM_EXPECT_TRUE(xp.add_system(
                SystemBuilder("Early", SystemPhase::FixedPrePhysics).execute(noop).build()).has_value());
            STRATUM_EXPECT_TRUE(xp.add_system(
                SystemBuilder("Late", SystemPhase::FixedPostPhysics)
                    .before("Early")
                    .execute(noop).build()).has_value());
            auto res = xp.build_schedule();
            STRATUM_EXPECT_FALSE(res.has_value());
            STRATUM_EXPECT_EQ(res.error().code, ErrorCode::ValidationError);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scheduler_automatic_conflict_serialization_ordering_and_export) {
    {
        SystemScheduler sched;
        std::vector<std::string> exec_log;

        // R-R pair: ReadA1 & ReadA2 both read TransformComponent & Config resource -> SAME parallel wave!
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("ReadA1", SystemPhase::FixedPostPhysics)
                .reads<TransformComponent>()
                .read_resource("Config")
                .execute([&](SystemContext&) { exec_log.push_back("ReadA1"); }).build()).has_value());
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("ReadA2", SystemPhase::FixedPostPhysics)
                .reads<TransformComponent>()
                .read_resource("Config")
                .execute([&](SystemContext&) { exec_log.push_back("ReadA2"); }).build()).has_value());

        // WriteA conflicts R-W with ReadA1 & ReadA2 -> Wave 1!
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("WriteA", SystemPhase::FixedPostPhysics)
                .writes<TransformComponent>()
                .execute([&](SystemContext&) { exec_log.push_back("WriteA"); }).build()).has_value());

        // WriteA2 conflicts W-W with WriteA -> Wave 2!
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("WriteA2", SystemPhase::FixedPostPhysics)
                .writes<TransformComponent>()
                .execute([&](SystemContext&) { exec_log.push_back("WriteA2"); }).build()).has_value());

        // ResWriter conflicts W-R with ReadA1/ReadA2 on "Config" -> Wave 1 (parallel with WriteA!)
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("ResWriter", SystemPhase::FixedPostPhysics)
                .write_resource("Config")
                .execute([&](SystemContext&) { exec_log.push_back("ResWriter"); }).build()).has_value());

        // Explicit before() overrides registration order WITHOUT false cycle even on W-W conflict!
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("FirstWriter", SystemPhase::VariableUpdate)
                .writes<MaterialComponent>()
                .execute([&](SystemContext&) { exec_log.push_back("FirstWriter"); }).build()).has_value());
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("PriorityWriter", SystemPhase::VariableUpdate)
                .writes<MaterialComponent>()
                .before("FirstWriter")
                .execute([&](SystemContext&) { exec_log.push_back("PriorityWriter"); }).build()).has_value());

        // Exclusive barrier isolates legacy plugin system cleanly into its own wave
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("LegacyBarrier", SystemPhase::RenderPrep)
                .exclusive(true)
                .execute([&](SystemContext&) { exec_log.push_back("LegacyBarrier"); }).build()).has_value());
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("RenderPrepAfter", SystemPhase::RenderPrep)
                .reads<TransformComponent>()
                .execute([&](SystemContext&) { exec_log.push_back("RenderPrepAfter"); }).build()).has_value());

        auto rep_res = sched.build_schedule();
        STRATUM_EXPECT_TRUE(rep_res.has_value());
        if (!rep_res) return;

        const auto& post_phase = rep_res->phases[static_cast<size_t>(SystemPhase::FixedPostPhysics)];
        STRATUM_EXPECT_EQ(post_phase.wave_count, 3u);
        STRATUM_EXPECT_EQ(post_phase.waves[0].systems.size(), 2u); // ReadA1, ReadA2
        STRATUM_EXPECT_EQ(post_phase.waves[0].parallel_width, 2u);
        STRATUM_EXPECT_EQ(post_phase.waves[1].systems.size(), 2u); // WriteA, ResWriter
        STRATUM_EXPECT_EQ(post_phase.waves[2].systems.size(), 1u); // WriteA2
        STRATUM_EXPECT_TRUE(rep_res->total_conflict_edges >= 5u);
        STRATUM_EXPECT_EQ(rep_res->total_explicit_edges, 1u);

        const auto& var_phase = rep_res->phases[static_cast<size_t>(SystemPhase::VariableUpdate)];
        STRATUM_EXPECT_EQ(var_phase.wave_count, 2u);
        STRATUM_EXPECT_EQ(var_phase.waves[0].systems[0], std::string("PriorityWriter"));
        STRATUM_EXPECT_EQ(var_phase.waves[1].systems[0], std::string("FirstWriter"));

        const auto& rp_phase = rep_res->phases[static_cast<size_t>(SystemPhase::RenderPrep)];
        STRATUM_EXPECT_EQ(rp_phase.wave_count, 2u);
        STRATUM_EXPECT_EQ(rp_phase.waves[0].systems[0], std::string("LegacyBarrier"));
        STRATUM_EXPECT_EQ(rp_phase.waves[1].systems[0], std::string("RenderPrepAfter"));

        // Execute single-threaded and verify exact order
        World w;
        STRATUM_EXPECT_TRUE(sched.run_phase(SystemPhase::FixedPostPhysics, w, 1.0f / 60.0f, nullptr).has_value());
        STRATUM_EXPECT_TRUE(sched.run_phase(SystemPhase::VariableUpdate, w, 1.0f / 60.0f, nullptr).has_value());
        STRATUM_EXPECT_TRUE(sched.run_phase(SystemPhase::RenderPrep, w, 1.0f / 60.0f, nullptr).has_value());

        STRATUM_EXPECT_EQ(exec_log.size(), 9u);
        STRATUM_EXPECT_EQ(exec_log[0], std::string("ReadA1"));
        STRATUM_EXPECT_EQ(exec_log[1], std::string("ReadA2"));
        STRATUM_EXPECT_EQ(exec_log[2], std::string("WriteA"));
        STRATUM_EXPECT_EQ(exec_log[3], std::string("ResWriter"));
        STRATUM_EXPECT_EQ(exec_log[4], std::string("WriteA2"));
        STRATUM_EXPECT_EQ(exec_log[5], std::string("PriorityWriter"));
        STRATUM_EXPECT_EQ(exec_log[6], std::string("FirstWriter"));
        STRATUM_EXPECT_EQ(exec_log[7], std::string("LegacyBarrier"));
        STRATUM_EXPECT_EQ(exec_log[8], std::string("RenderPrepAfter"));

        // Verify live timings + JSON & Graphviz DOT export
        const SystemScheduleReport live_rep = sched.schedule_report();
        for (const auto& s : live_rep.systems) {
            STRATUM_EXPECT_EQ(s.execution_count, 1ULL);
        }
        const std::string json_str = live_rep.to_json();
        STRATUM_EXPECT_TRUE(json_str.starts_with("{") && json_str.ends_with("}"));
        STRATUM_EXPECT_TRUE(json_str.find("\"PriorityWriter\"") != std::string::npos);
        STRATUM_EXPECT_TRUE(json_str.find("\"component_w_w\"") != std::string::npos);
        STRATUM_EXPECT_TRUE(json_str.find("\"resource_r_w\"") != std::string::npos);

        const std::string dot_str = live_rep.to_dot();
        STRATUM_EXPECT_TRUE(dot_str.find("digraph StratumSystemSchedule") != std::string::npos);
        STRATUM_EXPECT_TRUE(dot_str.find("\"PriorityWriter\" -> \"FirstWriter\"") != std::string::npos);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scheduler_command_buffer_deterministic_parallel_flush) {
    auto run_scenario = [](core::JobSystem* jobs) -> uint64_t {
        World world;
        std::vector<Entity> seeds;
        seeds.reserve(64u);
        for (uint32_t i = 0u; i < 64u; ++i) {
            Entity e = world.create_entity();
            world.add_component(e, SharedInputComp{static_cast<float>(i), 1.0f});
            world.add_component(e, CmdTempComp{static_cast<int32_t>(i)});
            seeds.push_back(e);
        }

        SystemScheduler sched;
        // 4 parallel systems in Wave 0 all record spawns, add_component, set_component, remove_component, destroy
        for (uint32_t s = 0u; s < 4u; ++s) {
            STRATUM_EXPECT_TRUE(sched.add_system(
                SystemBuilder("CmdWorker_" + std::to_string(s), SystemPhase::FixedPostPhysics)
                    .reads<SharedInputComp>()
                    .execute([s, &seeds](SystemContext& ctx) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            DeferredEntity de = ctx.cmd.spawn();
                            ctx.cmd.add_component(de, CmdTagComp{s, static_cast<uint32_t>(ctx.tick) * 10u + k});
                            ctx.cmd.set_component(de, FinalAccComp{static_cast<float>(s * 100u + k), s + k});
                        }
                        // Each worker mutates disjoint seed entities + removes CmdTempComp + destroys one
                        const uint32_t base = s * 16u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const Entity target = seeds[base + j];
                            ctx.cmd.set_component(target, CmdTagComp{s + 10u, j});
                            ctx.cmd.remove_component<CmdTempComp>(target);
                        }
                        if (ctx.tick == 2ULL) {
                            ctx.cmd.destroy(seeds[base + 15u]);
                        }
                    }).build()).has_value());
        }

        // Wave 1 reads freshly flushed CmdTagComp!
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("CmdConsumer", SystemPhase::FixedPostPhysics)
                .reads<CmdTagComp>()
                .writes<FinalAccComp>()
                .after("CmdWorker_0")
                .after("CmdWorker_1")
                .after("CmdWorker_2")
                .after("CmdWorker_3")
                .execute([](SystemContext& ctx) {
                    ctx.world.each<const CmdTagComp, FinalAccComp>(
                        [](Entity, const CmdTagComp& t, FinalAccComp& f) {
                            f.total += static_cast<float>(t.writer_id) * 0.5f + static_cast<float>(t.seq);
                            f.checksum ^= (t.writer_id * 1315423911u + t.seq);
                        });
                }).build()).has_value());

        STRATUM_EXPECT_TRUE(sched.build_schedule().has_value());
        for (uint64_t tick = 0ULL; tick < 5ULL; ++tick) {
            STRATUM_EXPECT_TRUE(sched.run_phase(
                SystemPhase::FixedPostPhysics, world, 1.0f / 60.0f, jobs,
                static_cast<double>(tick) / 60.0, tick).has_value());
        }

        // Hash alive count + every entity's CmdTagComp & FinalAccComp in entity-packed sorted order
        std::vector<std::tuple<uint64_t, uint32_t, uint32_t, float, uint32_t>> rows;
        world.each<const CmdTagComp>([&](Entity e, const CmdTagComp& t) {
            const auto* f = world.get<FinalAccComp>(e);
            rows.emplace_back(e.packed(), t.writer_id, t.seq, f ? f->total : -1.0f, f ? f->checksum : 0u);
        });
        std::sort(rows.begin(), rows.end());
        uint64_t h = hash_combine(kFnv1a64OffsetBasis, static_cast<uint64_t>(world.alive_count()));
        for (const auto& [ep, w_id, seq, tot, chk] : rows) {
            h = hash_combine(h, ep);
            h = hash_combine(h, static_cast<uint64_t>(w_id));
            h = hash_combine(h, static_cast<uint64_t>(seq));
            h = hash_combine(h, static_cast<uint64_t>(std::bit_cast<uint32_t>(tot)));
            h = hash_combine(h, static_cast<uint64_t>(chk));
        }
        return h;
    };

    {
        core::JobSystem jobs(4u);
        const uint64_t h_single = run_scenario(nullptr);
        const uint64_t h_parallel = run_scenario(&jobs);
        STRATUM_EXPECT_EQ(h_parallel, h_single);
        STRATUM_EXPECT_NE(h_single, 0ULL);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scheduler_18_systems_50k_entities_parallel_determinism_and_tsan_stress) {
    constexpr uint32_t kEntityCount = 50000u;
    constexpr uint64_t kTicks = 3ULL;

    auto run_50k = [&](core::JobSystem* jobs,
                       double& out_ms,
                       std::set<std::thread::id>* seen_tids,
                       SystemScheduleReport* out_report) -> uint64_t {
        World world;
        for (uint32_t i = 0u; i < kEntityCount; ++i) {
            Entity e = world.create_entity();
            world.add_component(e, SharedInputComp{
                static_cast<float>(i % 257u) * 0.1f,
                static_cast<float>((i * 7u) % 131u) * 0.05f
            });
            world.add_component(e, LaneComp<0>{});
            world.add_component(e, LaneComp<1>{});
            world.add_component(e, LaneComp<2>{});
            world.add_component(e, LaneComp<3>{});
            world.add_component(e, LaneComp<4>{});
            world.add_component(e, LaneComp<5>{});
            world.add_component(e, LaneComp<6>{});
            world.add_component(e, LaneComp<7>{});
            world.add_component(e, OutComp<0>{});
            world.add_component(e, OutComp<1>{});
            world.add_component(e, OutComp<2>{});
            world.add_component(e, OutComp<3>{});
            world.add_component(e, OutComp<4>{});
            world.add_component(e, OutComp<5>{});
            world.add_component(e, OutComp<6>{});
            world.add_component(e, OutComp<7>{});
            world.add_component(e, FinalAccComp{});
        }

        std::mutex tid_mutex;
        SystemScheduler sched;

        // Wave 0 (1 system): SeedWave
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("SeedWave", SystemPhase::FixedPostPhysics)
                .writes<SharedInputComp>()
                .execute([](SystemContext& ctx) {
                    ctx.world.each_chunk<SharedInputComp>([&](std::span<Entity>, std::span<SharedInputComp> s) {
                        for (size_t i = 0u; i < s.size(); ++i) {
                            s[i].a += ctx.dt;
                            s[i].b += 0.25f * ctx.dt;
                        }
                    });
                }).build()).has_value());

        // Wave 1 (8 parallel systems): Lane_0 .. Lane_7
        register_lane_system<0>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);
        register_lane_system<1>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);
        register_lane_system<2>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);
        register_lane_system<3>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);
        register_lane_system<4>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);
        register_lane_system<5>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);
        register_lane_system<6>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);
        register_lane_system<7>(sched, seen_tids ? &tid_mutex : nullptr, seen_tids);

        // Wave 2 (8 parallel systems): Combine_0 .. Combine_7
        register_combine_system<0>(sched);
        register_combine_system<1>(sched);
        register_combine_system<2>(sched);
        register_combine_system<3>(sched);
        register_combine_system<4>(sched);
        register_combine_system<5>(sched);
        register_combine_system<6>(sched);
        register_combine_system<7>(sched);

        // Wave 3 (1 system): ReduceFinal
        STRATUM_EXPECT_TRUE(sched.add_system(
            SystemBuilder("ReduceFinal", SystemPhase::FixedPostPhysics)
                .reads<OutComp<0>, OutComp<1>, OutComp<2>, OutComp<3>,
                       OutComp<4>, OutComp<5>, OutComp<6>, OutComp<7>>()
                .writes<FinalAccComp>()
                .execute([](SystemContext& ctx) {
                    ctx.world.each_chunk<const OutComp<0>, const OutComp<1>, const OutComp<2>, const OutComp<3>,
                                         const OutComp<4>, const OutComp<5>, const OutComp<6>, const OutComp<7>,
                                         FinalAccComp>(
                        [](std::span<Entity>,
                           std::span<const OutComp<0>> o0, std::span<const OutComp<1>> o1,
                           std::span<const OutComp<2>> o2, std::span<const OutComp<3>> o3,
                           std::span<const OutComp<4>> o4, std::span<const OutComp<5>> o5,
                           std::span<const OutComp<6>> o6, std::span<const OutComp<7>> o7,
                           std::span<FinalAccComp> fin) {
                            const size_t n = fin.size();
                            for (size_t i = 0u; i < n; ++i) {
                                const float sum = o0[i].accum + o1[i].accum + o2[i].accum + o3[i].accum +
                                                  o4[i].accum + o5[i].accum + o6[i].accum + o7[i].accum;
                                fin[i].total = sum;
                                fin[i].checksum ^= std::bit_cast<uint32_t>(sum);
                            }
                        });
                }).build()).has_value());

        auto compiled = sched.build_schedule();
        STRATUM_EXPECT_TRUE(compiled.has_value());
        if (out_report && compiled) {
            *out_report = *compiled;
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (uint64_t tick = 0ULL; tick < kTicks; ++tick) {
            STRATUM_EXPECT_TRUE(sched.run_phase(
                SystemPhase::FixedPostPhysics, world, 1.0f / 60.0f, jobs,
                static_cast<double>(tick) / 60.0, tick).has_value());
        }
        const auto t1 = std::chrono::steady_clock::now();
        out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (out_report) {
            *out_report = sched.schedule_report();
        }
        return hash_benchmark_world(world);
    };

    {
        const uint32_t workers = std::clamp<uint32_t>(std::thread::hardware_concurrency(), 2u, 8u);
        core::JobSystem jobs(workers);
        double single_ms = 0.0;
        double parallel_ms = 0.0;
        std::set<std::thread::id> parallel_tids;
        SystemScheduleReport rep{};

        const uint64_t h_single = run_50k(nullptr, single_ms, nullptr, nullptr);
        const uint64_t h_parallel = run_50k(&jobs, parallel_ms, &parallel_tids, &rep);

        std::printf("[scheduler 50k x 18sys x %llu ticks] single=%.2fms parallel=%.2fms (%.2fx, threads=%zu)\n",
                    static_cast<unsigned long long>(kTicks),
                    single_ms, parallel_ms,
                    (parallel_ms > 0.0) ? (single_ms / parallel_ms) : 0.0,
                    parallel_tids.size());

        // 1. BIT-EXACT identical state hash regardless of parallel thread scheduling!
        STRATUM_EXPECT_EQ(h_parallel, h_single);
        STRATUM_EXPECT_NE(h_single, 0ULL);

        // 2. Verified 18 systems, 4 waves, max parallel width 8, and genuine multi-thread concurrency!
        STRATUM_EXPECT_EQ(rep.total_systems, 18u);
        STRATUM_EXPECT_EQ(rep.total_waves, 4u);
        STRATUM_EXPECT_EQ(rep.max_parallel_width, 8u);
        STRATUM_EXPECT_TRUE(parallel_tids.size() >= 2u);
        for (const auto& s : rep.systems) {
            STRATUM_EXPECT_EQ(s.execution_count, kTicks);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
