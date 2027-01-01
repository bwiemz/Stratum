#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/particles/vfx_physics.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

#if defined(_WIN32)
    #include <cstdio>
    #define STRATUM_POPEN _popen
    #define STRATUM_PCLOSE _pclose
#else
    #include <cstdio>
    #include <sys/wait.h>
    #define STRATUM_POPEN popen
    #define STRATUM_PCLOSE pclose
#endif

namespace fs = std::filesystem;
using namespace stratum;

namespace {

struct NvmeTempDir {
    fs::path path;
    explicit NvmeTempDir(std::string_view tag) {
        static std::atomic<uint64_t> counter{0ULL};
        const fs::path base = fs::current_path() / "_scratch_vfx_cpu";
        path = base / (std::string(tag) + "_" +
                       std::to_string(core::os_pid()) + "_" +
                       std::to_string(counter.fetch_add(1ULL)));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::path parent = path.parent_path();
        if (fs::is_empty(parent, ec)) {
            fs::remove(parent, ec);
        }
    }
};

void write_text_file(const fs::path& p, std::string_view text) {
    std::error_code ec;
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::string make_ppm_4x4(uint8_t r, uint8_t g, uint8_t b) {
    std::string out = "P6\n4 4\n255\n";
    for (int i = 0; i < 16; ++i) {
        out.push_back(static_cast<char>(r));
        out.push_back(static_cast<char>(g));
        out.push_back(static_cast<char>(b));
    }
    return out;
}

#if defined(STRATUM_CLI_PATH)
std::string run_cli_capture(const std::string& cmd, int& out_exit_code) {
    std::string output;
#if defined(_WIN32)
    // cmd.exe removes the first and last quote of a command that has more than two, so add a pair for it to remove.
    const std::string line = "\"" + cmd + "\"";
#else
    const std::string& line = cmd;
#endif
    FILE* pipe = STRATUM_POPEN(line.c_str(), "r");
    if (!pipe) {
        out_exit_code = -1;
        return output;
    }
    char buf[1024];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        output.append(buf);
    }
    const int status = STRATUM_PCLOSE(pipe);
#if defined(_WIN32)
    out_exit_code = status;
#else
    out_exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : status;
#endif
    return output;
}
#endif

particles::VfxAsset make_showcase_asset() {
    particles::VfxAsset asset{};
    asset.name = "ShowcaseVfx";
    asset.seed = 2026u;
    asset.max_total_particles = 1024u;
    asset.max_sub_emitter_depth = 2u;

    // Stage 0: curl-noise embers + vortex + attractor + wind + collision -> impact_sparks
    particles::VfxEmitterStage embers{};
    embers.name = "curl_embers";
    embers.render_mode = particles::VfxRenderMode::SoftBillboard;
    embers.shape = particles::VfxEmitterShape::Ring;
    embers.blend_mode = particles::ParticleBlendMode::Additive;
    embers.max_particles = 128u;
    embers.spawn_rate = 30.0f;
    embers.bursts.push_back(particles::VfxBurstEvent{0.0f, 16u});
    embers.lifetime_min = 0.6f;
    embers.lifetime_max = 1.0f;
    embers.speed_min = 0.8f;
    embers.speed_max = 1.6f;
    embers.emit_direction = Float3{0.0f, -1.0f, 0.0f};
    embers.soft_fade_dist = 0.75f;
    embers.force_field.gravity_scale = 1.0f;
    embers.force_field.drag = 0.15f;
    embers.force_field.wind = Float3{0.5f, 0.0f, 0.25f};
    embers.force_field.curl_strength = 5.5f;
    embers.force_field.curl_frequency = 0.9f;
    embers.force_field.curl_speed = 0.7f;
    embers.force_field.curl_octaves = 2u;
    embers.force_field.vortex_strength = 1.8f;
    embers.force_field.attractor_strength = 0.6f;
    embers.collision.enabled = true;
    embers.collision.collide_ground_plane = true;
    embers.collision.ground_plane_y = 0.0f;
    embers.collision.collide_physics_world = true;
    embers.collision.bounce_restitution = 0.55f;
    embers.collision.friction = 0.25f;
    embers.collision.particle_radius = 0.06f;
    embers.sub_emitters.push_back(particles::VfxSubEmitterLink{
        particles::VfxSubEmitterTrigger::OnCollision, "impact_sparks", 3u, 0.2f, 1.0f
    });
    embers.sub_emitters.push_back(particles::VfxSubEmitterLink{
        particles::VfxSubEmitterTrigger::OnDeath, "impact_sparks", 2u, 0.1f, 0.9f
    });
    embers.texture_uri = "spark.ppm";

    // Stage 1: impact sparks (sub-emitter target)
    particles::VfxEmitterStage sparks{};
    sparks.name = "impact_sparks";
    sparks.render_mode = particles::VfxRenderMode::SoftBillboard;
    sparks.shape = particles::VfxEmitterShape::Sphere;
    sparks.max_particles = 256u;
    sparks.spawn_rate = 0.0f;
    sparks.lifetime_min = 0.25f;
    sparks.lifetime_max = 0.45f;
    sparks.speed_min = 1.5f;
    sparks.speed_max = 3.0f;
    sparks.force_field.gravity_scale = 1.0f;
    sparks.collision.enabled = true;
    sparks.collision.ground_plane_y = 0.0f;

    // Stage 2: ribbon trail with UV scroll
    particles::VfxEmitterStage rib{};
    rib.name = "slash_ribbon";
    rib.render_mode = particles::VfxRenderMode::Ribbon;
    rib.max_particles = 4u;
    rib.spawn_rate = 0.0f;
    rib.ribbon.max_points = 32u;
    rib.ribbon.lifetime_sec = 0.8f;
    rib.ribbon.min_vertex_distance = 0.03f;
    rib.ribbon.width_start = 0.35f;
    rib.ribbon.width_end = 0.03f;
    rib.ribbon.uv_scroll_speed = 2.0f;

    // Stage 3: spinning 3D mesh crystal shards referencing .obj asset
    particles::VfxEmitterStage shards{};
    shards.name = "crystal_shards";
    shards.render_mode = particles::VfxRenderMode::Mesh;
    shards.shape = particles::VfxEmitterShape::Cone;
    shards.max_particles = 32u;
    shards.spawn_rate = 8.0f;
    shards.bursts.push_back(particles::VfxBurstEvent{0.0f, 8u});
    shards.mesh.mesh_uri = "shard.obj";
    shards.mesh.spin_min = Float3{-3.0f, -4.0f, -2.0f};
    shards.mesh.spin_max = Float3{3.0f, 4.0f, 2.0f};
    shards.mesh.scale_min = 0.15f;
    shards.mesh.scale_max = 0.3f;
    shards.force_field.gravity_scale = 1.0f;

    asset.stages.push_back(std::move(embers));
    asset.stages.push_back(std::move(sparks));
    asset.stages.push_back(std::move(rib));
    asset.stages.push_back(std::move(shards));
    return asset;
}

} // namespace

STRATUM_TEST(vfx_strict_json_roundtrip_and_negative_rejection) {
    const particles::VfxAsset orig = make_showcase_asset();
    const std::string json = particles::serialize_stvfx_json(orig, true);
    auto reparsed = particles::parse_stvfx_json(json);
    STRATUM_EXPECT_TRUE(reparsed.has_value());
    if (reparsed) {
        STRATUM_EXPECT_EQ(reparsed->name, orig.name);
        STRATUM_EXPECT_EQ(reparsed->stages.size(), 4u);
        STRATUM_EXPECT_EQ(particles::serialize_stvfx_json(*reparsed, false),
                          particles::serialize_stvfx_json(orig, false));
        const auto deps = particles::collect_vfx_asset_dependencies(*reparsed);
        STRATUM_EXPECT_EQ(deps.size(), 2u);
        STRATUM_EXPECT_EQ(deps[0], "shard.obj");
        STRATUM_EXPECT_EQ(deps[1], "spark.ppm");
    }

    // Unknown key rejection
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"bad","bogus":1,"stages":[{"name":"a"}]})").has_value());

    // Duplicate key rejection
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"a","name":"b","stages":[{"name":"s"}]})").has_value());

    // UBSan float/uint overflow rejection (1e100 & 1e20)
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"ovf","stages":[{"name":"s","spawn_rate":1e100}]})").has_value());
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"ovf","seed":1e20,"stages":[{"name":"s"}]})").has_value());

    // Non-finite / trailing chars rejection
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"nan","stages":[{"name":"s","spawn_rate":NaN}]})").has_value());
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"tr","stages":[{"name":"s"}]} trailing)").has_value());

    // OOM cap violation
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"oom","stages":[{"name":"s","max_particles":999999}]})").has_value());

    // Non-monotonic curve times
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"c","stages":[{"name":"s","size_over_life":[{"time":0.8,"value":1},{"time":0.2,"value":0}]}]})").has_value());

    // Dangling sub-emitter target
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"d","stages":[{"name":"a","sub_emitters":[{"trigger":"on_death","target_stage":"missing"}]}]})").has_value());

    // Self-loop cycle
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"self","stages":[{"name":"a","sub_emitters":[{"trigger":"on_collision","target_stage":"a"}]}]})").has_value());

    // Multi-hop cycle A -> B -> C -> A
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"cyc","stages":[
            {"name":"a","sub_emitters":[{"trigger":"on_death","target_stage":"b"}]},
            {"name":"b","sub_emitters":[{"trigger":"on_collision","target_stage":"c"}]},
            {"name":"c","sub_emitters":[{"trigger":"on_birth","target_stage":"a"}]}
        ]})").has_value());

    // Chain depth > max_sub_emitter_depth
    STRATUM_EXPECT_TRUE(!particles::parse_stvfx_json(
        R"({"schema_version":1,"name":"deep","max_sub_emitter_depth":1,"stages":[
            {"name":"a","sub_emitters":[{"trigger":"on_death","target_stage":"b"}]},
            {"name":"b","sub_emitters":[{"trigger":"on_death","target_stage":"c"}]},
            {"name":"c"}
        ]})").has_value());
}

STRATUM_TEST(vfx_curl_noise_divergence_free) {
    constexpr float kH = 1.0e-3f;
    float max_div = 0.0f;
    float max_mag = 0.0f;
    const Vec3 probes[4] = {
        Vec3(0.3f, 1.1f, -0.7f),
        Vec3(-1.4f, 0.5f, 2.2f),
        Vec3(2.5f, -0.9f, 0.4f),
        Vec3(0.0f, 0.0f, 0.0f),
    };
    for (int ti = 0; ti < 3; ++ti) {
        const float t = static_cast<float>(ti) * 0.7f;
        for (const Vec3& p : probes) {
            const Vec3 c = particles::evaluate_curl_noise_3d(p, t, 1.1f, 2u);
            max_mag = std::max(max_mag, length(c));
            const float dvx = (particles::evaluate_curl_noise_3d(p + Vec3(kH, 0.0f, 0.0f), t, 1.1f, 2u).x -
                               particles::evaluate_curl_noise_3d(p - Vec3(kH, 0.0f, 0.0f), t, 1.1f, 2u).x) / (2.0f * kH);
            const float dvy = (particles::evaluate_curl_noise_3d(p + Vec3(0.0f, kH, 0.0f), t, 1.1f, 2u).y -
                               particles::evaluate_curl_noise_3d(p - Vec3(0.0f, kH, 0.0f), t, 1.1f, 2u).y) / (2.0f * kH);
            const float dvz = (particles::evaluate_curl_noise_3d(p + Vec3(0.0f, 0.0f, kH), t, 1.1f, 2u).z -
                               particles::evaluate_curl_noise_3d(p - Vec3(0.0f, 0.0f, kH), t, 1.1f, 2u).z) / (2.0f * kH);
            max_div = std::max(max_div, std::abs(dvx + dvy + dvz));
        }
    }
    STRATUM_EXPECT_TRUE(max_mag > 0.25f);
    STRATUM_EXPECT_TRUE(max_div < 0.05f);
}

STRATUM_TEST(vfx_simulation_physics_collision_subemitters_ribbon_mesh_and_lwc) {
    // Real PhysicsWorld collider platform at y = 1.0 under the emitter at y = 2.0
    physics::PhysicsWorld phys;
    physics::BodyDesc box_desc{};
    box_desc.type = ecs::BodyType::Static;
    box_desc.position = Vec3(0.0f, 0.9f, 0.0f);
    box_desc.collider = physics::ColliderShape::box(Vec3(10.0f, 0.1f, 10.0f));
    const auto bh = phys.create_body(box_desc);
    STRATUM_EXPECT_TRUE(bh != physics::kInvalidBody);
    phys.step(1.0f / 60.0f);

    particles::VfxPhysicsWorldQueryState qs{};
    qs.world = &phys;
    const particles::VfxCollisionQuery pq = particles::make_physics_vfx_collision_query(qs);

    auto run_sim = [&]() -> std::pair<uint64_t, particles::VfxGraphStats> {
        particles::VfxGraphInstance g;
        STRATUM_EXPECT_TRUE(g.init(make_showcase_asset()).has_value());
        g.set_origin(Vec3(0.0f, 2.0f, 0.0f));
        for (int t = 0; t < 75; ++t) {
            const float ang = static_cast<float>(t) * 0.08f;
            g.set_origin(Vec3(std::cos(ang) * 0.8f, 2.0f, std::sin(ang) * 0.8f));
            g.step(1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), &pq);
        }
        particles::ParticleRenderData rd;
        particles::ParticleVec<particles::VfxMeshParticleInstance> meshes;
        g.build_render_data(Vec3(0.0f, 2.5f, 6.0f), rd, meshes);
        STRATUM_EXPECT_TRUE(!rd.additive_billboards.empty());
        STRATUM_EXPECT_TRUE(!rd.additive_ribbon_verts.empty());
        STRATUM_EXPECT_TRUE(!meshes.empty());
        // Ribbon UV scroll must shift u past 1.0
        bool scrolled_uv = false;
        for (const auto& rv : rd.additive_ribbon_verts) {
            if (rv.u > 1.5f) { scrolled_uv = true; break; }
        }
        STRATUM_EXPECT_TRUE(scrolled_uv);
        const auto st = g.stats();
        const uint64_t h = g.compute_state_hash();
        g.clear();
        return {h, st};
    };

    const auto [h1, st1] = run_sim();
    const auto [h2, st2] = run_sim();
    STRATUM_EXPECT_EQ(h1, h2);
    STRATUM_EXPECT_TRUE(st1.collision_events > 0u);
    STRATUM_EXPECT_TRUE(st1.sub_emitter_events > 0u);
    STRATUM_EXPECT_TRUE(st1.active_ribbons == 1u);
    STRATUM_EXPECT_TRUE(st1.ribbon_verts >= 10u);
    STRATUM_EXPECT_TRUE(st1.mesh_alive > 0u);
    (void)st2;

    // Verify curl-noise changes particle trajectory vs curl=0 AND mesh spins over time
    particles::VfxAsset a_curl = make_showcase_asset();
    particles::VfxAsset a_nocurl = a_curl;
    a_nocurl.stages[0].force_field.curl_strength = 0.0f;
    particles::VfxGraphInstance gc, gn;
    STRATUM_EXPECT_TRUE(gc.init(a_curl).has_value());
    STRATUM_EXPECT_TRUE(gn.init(a_nocurl).has_value());
    gc.set_origin(Vec3(0.0f, 2.0f, 0.0f));
    gn.set_origin(Vec3(0.0f, 2.0f, 0.0f));
    gc.step(1.0f / 60.0f);
    gn.step(1.0f / 60.0f);
    const Quat init_q = gc.find_stage("crystal_shards")->mesh_states[0].rotation;
    for (int t = 0; t < 20; ++t) {
        gc.step(1.0f / 60.0f);
        gn.step(1.0f / 60.0f);
    }
    STRATUM_EXPECT_NE(gc.compute_state_hash(), gn.compute_state_hash());
    const Quat later_q = gc.find_stage("crystal_shards")->mesh_states[0].rotation;
    const float qdot = std::abs(init_q.x * later_q.x + init_q.y * later_q.y + init_q.z * later_q.z + init_q.w * later_q.w);
    STRATUM_EXPECT_TRUE(qdot < 0.99f);

    // Rank 16 LWC rebase parity check
    const Vec3 pre_origin = gc.origin_pos();
    const Vec3 pre_p0(gc.stages()[0].particles[0].pos_age.x,
                      gc.stages()[0].particles[0].pos_age.y,
                      gc.stages()[0].particles[0].pos_age.z);
    const Vec3 shift(-4096.0f, 0.0f, 2048.0f);
    gc.rebase_origin(shift);
    STRATUM_EXPECT_NEAR(gc.origin_pos().x, pre_origin.x + shift.x, 1e-3f);
    STRATUM_EXPECT_NEAR(gc.origin_pos().z, pre_origin.z + shift.z, 1e-3f);
    STRATUM_EXPECT_NEAR(gc.stages()[0].particles[0].pos_age.x, pre_p0.x + shift.x, 1e-3f);
    STRATUM_EXPECT_NEAR(gc.stages()[0].particles[0].pos_age.z, pre_p0.z + shift.z, 1e-3f);
    gc.clear();
    gn.clear();
}

STRATUM_TEST(vfx_hot_reload_and_safe_fallback) {
    particles::VfxGraphInstance g;
    particles::VfxAsset asset = make_showcase_asset();
    STRATUM_EXPECT_TRUE(g.init(asset).has_value());
    g.set_origin(Vec3(0.0f, 2.0f, 0.0f));
    for (int t = 0; t < 10; ++t) g.step(1.0f / 60.0f);
    const uint32_t alive_before = g.stats().total_alive;
    STRATUM_EXPECT_TRUE(alive_before > 0u);

    // Valid live reload preserves matching stages & bumps generation
    asset.stages[0].force_field.curl_strength = 9.0f;
    std::string err;
    STRATUM_EXPECT_TRUE(g.reload_from_json(particles::serialize_stvfx_json(asset, false), &err).has_value());
    STRATUM_EXPECT_EQ(g.reload_generation(), 1u);
    STRATUM_EXPECT_EQ(g.stats().total_alive, alive_before);
    STRATUM_EXPECT_NEAR(g.find_stage("curl_embers")->stage.force_field.curl_strength, 9.0f, 1e-4f);

    // Invalid reload (cycle + unknown key) must preserve state_hash bit-for-bit!
    const uint64_t hash_before = g.compute_state_hash();
    const auto bad = g.reload_from_json(
        R"({"schema_version":1,"name":"cyc","stages":[{"name":"a","sub_emitters":[{"trigger":"on_death","target_stage":"a"}]}]})",
        &err);
    STRATUM_EXPECT_TRUE(!bad.has_value());
    STRATUM_EXPECT_TRUE(!err.empty());
    STRATUM_EXPECT_EQ(g.failed_reload_count(), 1u);
    STRATUM_EXPECT_EQ(g.reload_generation(), 1u);
    STRATUM_EXPECT_EQ(g.compute_state_hash(), hash_before);
    g.clear();
}

// A live spawn rate of zero switches a stage off. A ribbon has no spawn rate of its own, but it must obey too.
STRATUM_TEST(vfx_zero_spawn_rate_override_stops_a_ribbon) {
    particles::VfxGraphInstance g;
    STRATUM_EXPECT_TRUE(g.init(make_showcase_asset()).has_value());
    float x = 0.0f;
    const auto move = [&](int ticks) {
        for (int t = 0; t < ticks; ++t) {
            x += 0.1f;
            g.set_origin(Vec3(x, 1.0f, 0.0f));
            g.step(1.0f / 60.0f);
        }
    };
    const auto points = [&] { return g.find_stage("slash_ribbon")->ribbon.point_count(); };
    const auto set_scale = [&](float scale) {
        particles::VfxStageOverride ov{};
        ov.spawn_rate_scale = scale;
        STRATUM_EXPECT_TRUE(g.set_stage_override("slash_ribbon", ov).has_value());
    };

    move(20);
    const uint32_t drawn = points();
    STRATUM_EXPECT_TRUE(drawn >= 2u);

    // Off: no new points while the emitter moves on, and the old ones fade after their lifetime (0.8 s).
    set_scale(0.0f);
    move(10);
    STRATUM_EXPECT_TRUE(points() <= drawn);
    move(60);
    STRATUM_EXPECT_EQ(points(), 0u);

    // On again: the trail starts where the emitter is now and does not connect to where it was.
    set_scale(1.0f);
    const float restart_x = x;
    move(10);
    STRATUM_EXPECT_TRUE(points() >= 2u);
    for (const particles::RibbonPoint& p : g.find_stage("slash_ribbon")->ribbon.points()) {
        STRATUM_EXPECT_TRUE(p.position.x >= restart_x);
    }
    g.clear();
}

STRATUM_TEST(vfx_dependency_graph_cook_cli_and_mcp) {
    NvmeTempDir tmp("dep_cli_mcp");
    const fs::path proj = tmp.path / "proj";
    const fs::path cooked = tmp.path / "cooked";
    const fs::path tex_path = proj / "spark.ppm";
    const fs::path obj_path = proj / "shard.obj";
    const fs::path vfx_path = proj / "fx.stvfx";
    const fs::path scene_path = proj / "main.stscene";

    write_text_file(tex_path, make_ppm_4x4(255u, 180u, 80u));
    write_text_file(obj_path, "v 0 1 0\nv -1 -1 0\nv 1 -1 0\nf 1 2 3\n");
    STRATUM_EXPECT_TRUE(particles::save_stvfx_atomic(vfx_path, make_showcase_asset()).has_value());
    write_text_file(scene_path, R"st(
scene "VfxDepScene" {
  version: 2
  camera "Cam" { pos: [0, 2, 6], look_at: [0, 1, 0], primary: true }
  entity "Fx" {
    pos: [0, 1, 0]
    particle_emitter: { vfx_uri: "fx.stvfx" }
  }
}
)st");

    // 1. Rank 10 dependency graph + incremental cook invalidation when texture changes
    assets::AssetDatabase db;
    STRATUM_EXPECT_TRUE(db.scan(proj).has_value());
    const auto* vfx_rec = db.find_by_path(vfx_path);
    const auto* tex_rec = db.find_by_path(tex_path);
    const auto* obj_rec = db.find_by_path(obj_path);
    const auto* scene_rec = db.find_by_path(scene_path);
    STRATUM_EXPECT_TRUE(vfx_rec != nullptr && vfx_rec->type == assets::AssetType::Vfx);
    STRATUM_EXPECT_TRUE(tex_rec != nullptr && obj_rec != nullptr && scene_rec != nullptr);
    if (vfx_rec && tex_rec && obj_rec && scene_rec) {
        const auto deps = db.dependencies_of(vfx_rec->uuid, true);
        STRATUM_EXPECT_TRUE(deps.size() >= 2u);
        const auto sdeps = db.dependencies_of(scene_rec->uuid, true);
        bool has_vfx = false, has_tex = false, has_obj = false;
        for (const auto& u : sdeps) {
            if (u == vfx_rec->uuid) has_vfx = true;
            if (u == tex_rec->uuid) has_tex = true;
            if (u == obj_rec->uuid) has_obj = true;
        }
        STRATUM_EXPECT_TRUE(has_vfx && has_tex && has_obj);
    }

    // 1b. Cross-system vfx_uri parity: validate_scene, SceneTransaction, prefab override & deps
    {
        auto loaded_scene = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(loaded_scene.has_value());
        if (loaded_scene) {
            assets::AssetRegistry reg;
            auto staged = scene::StagedScene::stage_document(*loaded_scene, reg, proj, true);
            STRATUM_EXPECT_TRUE(staged.has_value());
            if (staged) {
                ecs::World sw;
                auto emap = staged->commit_instantiate(sw);
                STRATUM_EXPECT_TRUE(emap.has_value());
                if (emap) {
                    const auto it = emap->entities.find("Fx");
                    STRATUM_EXPECT_TRUE(it != emap->entities.end());
                    const auto* pec = (it != emap->entities.end()) ? sw.get<ecs::ParticleEmitterComponent>(it->second) : nullptr;
                    STRATUM_EXPECT_TRUE(pec != nullptr && pec->vfx_uri == "fx.stvfx");
                }
            }

            // Missing vfx_uri file rejected by SceneTransaction
            scene::SceneDocument missing_doc = *loaded_scene;
            missing_doc.entities[0].particle_emitter->vfx_uri = "nonexistent.stvfx";
            STRATUM_EXPECT_TRUE(!scene::StagedScene::stage_document(missing_doc, reg, proj, true).has_value());

            // Invalid asset:// UUID and bare file:// rejected by validate_scene
            scene::SceneDocument bad_uuid_doc = *loaded_scene;
            bad_uuid_doc.entities[0].particle_emitter->vfx_uri = "asset://not-a-valid-uuid";
            STRATUM_EXPECT_TRUE(!scene::validate_scene(bad_uuid_doc).has_value());
            scene::SceneDocument bad_file_doc = *loaded_scene;
            bad_file_doc.entities[0].particle_emitter->vfx_uri = "file://";
            STRATUM_EXPECT_TRUE(!scene::validate_scene(bad_file_doc).has_value());

            // Prefab override set & remove_component on particle_emitter.vfx_uri
            scene::SceneEntity pe_ent = loaded_scene->entities[0];
            scene::PrefabOverride ov_set{};
            ov_set.field_path = "particle_emitter.vfx_uri";
            ov_set.value = scene::JsonValue("alt.stvfx");
            STRATUM_EXPECT_TRUE(scene::apply_prefab_override(pe_ent, ov_set).has_value());
            STRATUM_EXPECT_EQ(pe_ent.particle_emitter->vfx_uri, "alt.stvfx");

            scene::PrefabDocument pdoc{};
            pdoc.entities.push_back(pe_ent);
            const auto pdeps = scene::extract_prefab_dependencies(pdoc);
            bool found_alt = false;
            for (const auto& d : pdeps) if (d == "alt.stvfx") found_alt = true;
            STRATUM_EXPECT_TRUE(found_alt);

            scene::PrefabOverride ov_rm{};
            ov_rm.field_path = "particle_emitter.vfx_uri";
            ov_rm.remove_component = true;
            STRATUM_EXPECT_TRUE(scene::apply_prefab_override(pe_ent, ov_rm).has_value());
            STRATUM_EXPECT_TRUE(pe_ent.particle_emitter->vfx_uri.empty());
        }
    }

    assets::AssetCooker cooker;
    assets::CookOptions copts{};
    copts.cache_dir = cooked;
    auto c1 = cooker.cook_project(db, copts);
    STRATUM_EXPECT_TRUE(c1.has_value() && c1->stats.cooked_count > 0u);
    auto c2 = cooker.cook_project(db, copts);
    STRATUM_EXPECT_TRUE(c2.has_value() && c2->stats.skipped_up_to_date == c2->stats.total_assets);

    // Mutate spark.ppm -> incremental cook must invalidate both spark.ppm and dependent fx.stvfx!
    write_text_file(tex_path, make_ppm_4x4(64u, 220u, 255u));
    STRATUM_EXPECT_TRUE(db.scan(proj).has_value());
    auto c3 = cooker.cook_project(db, copts);
    STRATUM_EXPECT_TRUE(c3.has_value() && c3->stats.cooked_count >= 2u);

    // 2. CLI stratum vfx-inspect --json positive & negative gates
#if defined(STRATUM_CLI_PATH)
    {
        int rc = -1;
        const std::string cmd_ok = std::string("\"") + STRATUM_CLI_PATH +
            "\" vfx-inspect --asset \"" + vfx_path.string() +
            "\" --simulate-ticks 45 --hot-reload-check --json";
        const std::string out_ok = run_cli_capture(cmd_ok, rc);
        STRATUM_EXPECT_EQ(rc, 0);
        auto j = scene::parse_json(out_ok);
        STRATUM_EXPECT_TRUE(j.has_value());
        if (j) {
            STRATUM_EXPECT_TRUE(j->find("ok") && j->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(j->find("hot_reload_fallback_ok") && j->find("hot_reload_fallback_ok")->bool_val);
            STRATUM_EXPECT_TRUE(j->find("collision_events") && j->find("collision_events")->number_val > 0.0);
        }

        const fs::path bad_path = proj / "bad_cycle.stvfx";
        write_text_file(bad_path,
            R"({"schema_version":1,"name":"cyc","stages":[{"name":"a","sub_emitters":[{"trigger":"on_death","target_stage":"a"}]}]})");
        const std::string cmd_bad = std::string("\"") + STRATUM_CLI_PATH +
            "\" vfx-inspect --asset \"" + bad_path.string() + "\" --json";
        const std::string out_bad = run_cli_capture(cmd_bad, rc);
        STRATUM_EXPECT_NE(rc, 0);
        auto jb = scene::parse_json(out_bad);
        STRATUM_EXPECT_TRUE(jb.has_value() && jb->find("ok") && !jb->find("ok")->bool_val);
    }
#endif

    // 3. MCP vfx.inspect & vfx.edit (43 built-in tools + atomic reject on cycle!)
    {
        STRATUM_EXPECT_EQ(mcp::AuthoringSession::tool_definitions().size(), 43u);
        STRATUM_EXPECT_TRUE(mcp::AuthoringSession::is_known_tool("vfx.inspect"));
        STRATUM_EXPECT_TRUE(mcp::AuthoringSession::is_known_tool("vfx.edit"));

        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = proj;
        scfg.scene_path = scene_path;
        scfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        scene::JsonValue ins_args = scene::JsonValue::make_object();
        ins_args.set("path", vfx_path.string());
        ins_args.set("simulate_ticks", 30u);
        auto ins = sess.call_tool("vfx.inspect", ins_args);
        STRATUM_EXPECT_TRUE(ins.has_value());
        if (ins) {
            STRATUM_EXPECT_TRUE(ins->find("ok") && ins->find("ok")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(ins->find("stage_count")->number_val), 4u);
        }

        // Valid atomic edit
        auto edit_ok = sess.call_tool("vfx.edit", *scene::parse_json(
            R"({"path":"fx.stvfx","ops":[{"op":"set_stage_field","stage":"curl_embers","field":"curl_strength","value":7.25},{"op":"add_burst","stage":"curl_embers","time_sec":0.25,"count":10}]})"));
        STRATUM_EXPECT_TRUE(edit_ok.has_value());
        const std::string saved_after_ok = read_text_file(vfx_path);
        STRATUM_EXPECT_TRUE(saved_after_ok.find("7.25") != std::string::npos);

        // Regression (#1271): upsert_stage referencing another existing stage via sub_emitters must succeed
        auto upsert_ok = sess.call_tool("vfx.edit", *scene::parse_json(
            R"({"path":"fx.stvfx","ops":[{"op":"upsert_stage","stage":{"name":"curl_embers","render_mode":"soft_billboard","max_particles":128,"spawn_rate":20,"sub_emitters":[{"trigger":"on_collision","target_stage":"impact_sparks","emit_count":2}]}}]})"));
        STRATUM_EXPECT_TRUE(upsert_ok.has_value());
        STRATUM_EXPECT_TRUE(read_text_file(vfx_path).find("impact_sparks") != std::string::npos);

        // Negative upsert_stage introducing cycle must fail atomically
        const std::string saved_before_cyc = read_text_file(vfx_path);
        auto upsert_cyc = sess.call_tool("vfx.edit", *scene::parse_json(
            R"({"path":"fx.stvfx","ops":[{"op":"upsert_stage","stage":{"name":"impact_sparks","render_mode":"soft_billboard","max_particles":64,"sub_emitters":[{"trigger":"on_death","target_stage":"curl_embers","emit_count":1}]}}]})"));
        STRATUM_EXPECT_TRUE(!upsert_cyc.has_value());
        STRATUM_EXPECT_EQ(read_text_file(vfx_path), saved_before_cyc);

        // Regression (#1271): MCP scene.patch sets particle_emitter.vfx_uri
        const fs::path alt_vfx = proj / "alt_fx.stvfx";
        STRATUM_EXPECT_TRUE(particles::save_stvfx_atomic(alt_vfx, make_showcase_asset()).has_value());
        auto patch_ok = sess.call_tool("scene.patch", *scene::parse_json(
            R"({"ops":[{"op":"set","entity":"Fx","field":"particle_emitter.vfx_uri","value":"alt_fx.stvfx"}]})"));
        STRATUM_EXPECT_TRUE(patch_ok.has_value());
        const auto fx_it = sess.edit_world().has_any<ecs::ParticleEmitterComponent>();
        STRATUM_EXPECT_TRUE(fx_it);
        bool saw_alt_vfx = false;
        sess.edit_world().each<ecs::ParticleEmitterComponent>([&](ecs::Entity, const ecs::ParticleEmitterComponent& pec) {
            if (pec.vfx_uri == "alt_fx.stvfx") saw_alt_vfx = true;
        });
        STRATUM_EXPECT_TRUE(saw_alt_vfx);

        // Negative atomic edit (self-loop cycle) must fail and leave disk file untouched!
        auto edit_bad = sess.call_tool("vfx.edit", *scene::parse_json(
            R"({"path":"fx.stvfx","ops":[{"op":"replace_asset","source":"{\"schema_version\":1,\"name\":\"bad\",\"stages\":[{\"name\":\"x\",\"sub_emitters\":[{\"trigger\":\"on_collision\",\"target_stage\":\"x\"}]}]}"}]})"));
        STRATUM_EXPECT_TRUE(!edit_bad.has_value());
        STRATUM_EXPECT_EQ(read_text_file(vfx_path), saved_before_cyc);
        sess.shutdown();
    }
}

STRATUM_TEST(vfx_huge_dt_local_collision_and_snapshot_bounds) {
    // 1. Huge dt (1e35f) must not poison elapsed_sec or spawn_accum with inf/NaN
    {
        particles::VfxGraphInstance g;
        STRATUM_EXPECT_TRUE(g.init(make_showcase_asset()).has_value());
        g.set_origin(Vec3(0.0f, 2.0f, 0.0f));
        g.step(1.0e35f, Vec3(0.0f, -9.81f, 0.0f));
        STRATUM_EXPECT_TRUE(std::isfinite(g.elapsed_sec()));
        for (const auto& rt : g.stages()) {
            STRATUM_EXPECT_TRUE(std::isfinite(rt.elapsed_sec));
            STRATUM_EXPECT_TRUE(std::isfinite(rt.spawn_accum));
            for (const auto& p : rt.particles) {
                STRATUM_EXPECT_TRUE(std::isfinite(p.pos_age.x) && std::isfinite(p.pos_age.y) &&
                                    std::isfinite(p.pos_age.z) && std::isfinite(p.pos_age.w));
            }
        }
        // Subsequent normal tick still runs cleanly
        g.step(1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f));
        STRATUM_EXPECT_TRUE(g.stats().total_spawned > 0u);
        g.clear();
    }

    // 2. Local-space rotated emitter collides & bounces against world ground plane
    {
        particles::VfxAsset a{};
        a.name = "LocalRotBounce";
        a.seed = 42u;
        a.max_total_particles = 128u;
        a.max_sub_emitter_depth = 1u;

        particles::VfxEmitterStage parent{};
        parent.name = "parent";
        parent.space = particles::ParticleSpace::Local;
        parent.shape = particles::VfxEmitterShape::Point;
        parent.max_particles = 16u;
        parent.spawn_rate = 0.0f;
        parent.bursts.push_back(particles::VfxBurstEvent{0.0f, 4u});
        parent.emit_direction = Float3{1.0f, 0.0f, 0.0f}; // rotated -90 deg Z -> world (0, -1, 0)
        parent.spread_deg = 0.0f;
        parent.speed_min = 4.0f;
        parent.speed_max = 4.0f;
        parent.lifetime_min = 2.0f;
        parent.lifetime_max = 2.0f;
        parent.collision.enabled = true;
        parent.collision.collide_ground_plane = true;
        parent.collision.ground_plane_y = 0.0f;
        parent.collision.bounce_restitution = 0.8f;
        parent.collision.friction = 0.0f;
        parent.collision.particle_radius = 0.05f;
        parent.sub_emitters.push_back(particles::VfxSubEmitterLink{
            particles::VfxSubEmitterTrigger::OnCollision, "sparks", 2u, 0.0f, 1.0f
        });

        particles::VfxEmitterStage sparks{};
        sparks.name = "sparks";
        sparks.max_particles = 32u;
        sparks.spawn_rate = 0.0f;
        sparks.lifetime_min = 1.0f;
        sparks.lifetime_max = 1.0f;

        a.stages.push_back(parent);
        a.stages.push_back(sparks);

        particles::VfxGraphInstance g;
        STRATUM_EXPECT_TRUE(g.init(a).has_value());
        const Quat rot_m90z = normalize(Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), -1.57079632679f));
        g.set_origin(Vec3(0.0f, 0.5f, 0.0f), rot_m90z);
        for (int t = 0; t < 20; ++t) {
            g.step(1.0f / 60.0f, Vec3::zero());
        }
        STRATUM_EXPECT_TRUE(g.stats().collision_events > 0u);
        STRATUM_EXPECT_TRUE(g.stats().sub_emitter_events > 0u);
        // After bouncing off y=0, world vy > 0 corresponds to local vx < 0 under -90 deg Z rotation
        const auto& p0 = g.stages()[0].particles[0];
        STRATUM_EXPECT_TRUE(p0.vel_lifetime.x < -1.0f);
        g.clear();
    }

    // 3. restore_snapshot rejects corrupted snapshots transactionally
    {
        particles::VfxGraphInstance g;
        STRATUM_EXPECT_TRUE(g.init(make_showcase_asset()).has_value());
        g.set_origin(Vec3(0.0f, 2.0f, 0.0f));
        for (int t = 0; t < 5; ++t) g.step(1.0f / 60.0f);
        const uint64_t expected_hash = g.compute_state_hash();
        const auto good = g.capture_snapshot();

        auto bad_sz = good;
        bad_sz.stages[0].particles.pop_back();
        g.restore_snapshot(bad_sz);
        STRATUM_EXPECT_EQ(g.compute_state_hash(), expected_hash);

        auto bad_alive = good;
        bad_alive.stages[0].alive_count = bad_alive.asset.stages[0].max_particles + 10u;
        g.restore_snapshot(bad_alive);
        STRATUM_EXPECT_EQ(g.compute_state_hash(), expected_hash);

        auto bad_asset = good;
        bad_asset.asset.stages.clear();
        g.restore_snapshot(bad_asset);
        STRATUM_EXPECT_EQ(g.compute_state_hash(), expected_hash);

        auto bad_nan = good;
        bad_nan.elapsed_sec = std::numeric_limits<float>::quiet_NaN();
        g.restore_snapshot(bad_nan);
        STRATUM_EXPECT_EQ(g.compute_state_hash(), expected_hash);

        g.clear();
    }
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_vfx_authoring_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
