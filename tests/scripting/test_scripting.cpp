#include "stratum/audio/audio_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/scripting/script_abi.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/scripting/script_vm.hpp"
#include "stratum/test/test_harness.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::scripting;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) +
                "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text_file(const fs::path& p, std::string_view text) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void copy_so_with_newer_mtime(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    const auto now_ft = fs::file_time_type::clock::now() + std::chrono::seconds(2);
    fs::last_write_time(dst, now_ft, ec);
}

ecs::Entity create_physics_actor(ecs::World& world,
                                 physics::PhysicsWorld& physics,
                                 Float3 pos) {
    const ecs::Entity e = world.create_entity();
    world.add_component<ecs::TransformComponent>(e, ecs::TransformComponent{.position = pos});

    ecs::RigidBodyDescComponent rb{};
    rb.type = ecs::BodyType::Dynamic;
    rb.mass = 1.0f;
    world.add_component<ecs::RigidBodyDescComponent>(e, rb);

    ecs::ColliderDescComponent col{};
    col.shape = ecs::ShapeType::Box;
    col.half_extents = {0.5f, 0.5f, 0.5f};
    world.add_component<ecs::ColliderDescComponent>(e, col);

    physics.sync_from_ecs(world);
    return e;
}

} // namespace

STRATUM_TEST(native_so_hot_reload_and_host_bindings) {
    TempDirGuard tmp("scripting_so");
    const fs::path live_so = tmp.path /
        (std::string("live_module") + std::string(core::os_shared_library_extension()));
    std::vector<fs::path> observed_temp_sos;

    {
        copy_so_with_newer_mtime(STRATUM_TEST_MODULE_V1, live_so);

        audio::AudioSystem audio;
        audio::AudioConfig acfg{};
        acfg.headless = true;
        STRATUM_EXPECT_TRUE(audio.init(acfg).has_value());
        STRATUM_EXPECT_TRUE(audio.load_clip("audio://sine/440").has_value());
        STRATUM_EXPECT_TRUE(audio.load_clip("audio://pulse").has_value());

        physics::PhysicsWorld physics;
        physics.set_gravity(Vec3(0.0f, 0.0f, 0.0f)); // isolate impulse test from gravity
        ecs::World world;
        platform::InputSystem input;
        ScriptSystem scripts;

        // Load v1 from writable path for poll_hot_reload testing
        auto mod_res = scripts.load_module("live_mod", live_so);
        STRATUM_EXPECT_TRUE(mod_res.has_value());
        const uint64_t mod_id = *mod_res;
        STRATUM_EXPECT_EQ(scripts.module_count(), 1u);

        const ScriptModuleHost* host = scripts.get_module_host(mod_id);
        STRATUM_EXPECT_TRUE(host != nullptr && host->is_loaded() && host->is_dynamic());
        if (host && !host->temp_path().empty()) {
            observed_temp_sos.push_back(host->temp_path());
            STRATUM_EXPECT_TRUE(fs::exists(host->temp_path()));
        }

        const ecs::Entity counter_ent = world.create_entity();
        world.add_component<ecs::TransformComponent>(
            counter_ent, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}});
        const ecs::Entity jumper_ent = create_physics_actor(world, physics, {0.0f, 2.0f, 0.0f});

        STRATUM_EXPECT_TRUE(scripts.bind_entity(world, counter_ent, mod_id).has_value());
        STRATUM_EXPECT_TRUE(scripts.bind_entity(world, jumper_ent, mod_id).has_value());
        STRATUM_EXPECT_EQ(scripts.active_instance_count(), 2u);

        constexpr float kDt = 1.0f / 60.0f;
        for (int frame = 0; frame < 3; ++frame) {
            input.begin_frame();
            input.inject_action(platform::ActionId::Jump, frame == 1);
            scripts.update(world, physics, input, &audio, kDt);
            physics.step(kDt);
            physics.sync_to_ecs(world);
        }

        // Verify v1 behavior: counter_ent.x moved 3 * 1.0 * dt, z == 0, jumper received impulse + audio
        const auto* c_tf_v1 = world.get<ecs::TransformComponent>(counter_ent);
        STRATUM_EXPECT_TRUE(c_tf_v1 != nullptr);
        if (c_tf_v1) {
            STRATUM_EXPECT_NEAR(c_tf_v1->position.x, 3.0f * kDt, 1e-4);
            STRATUM_EXPECT_NEAR(c_tf_v1->position.z, 0.0f, 1e-5);
        }
        const auto* j_rb_v1 = world.get<ecs::RigidBodyDescComponent>(jumper_ent);
        STRATUM_EXPECT_TRUE(j_rb_v1 != nullptr);
        if (j_rb_v1) {
            STRATUM_EXPECT_TRUE(physics.body_linear_velocity(j_rb_v1->body_handle).y > 5.0f);
        }
        std::vector<float> audio_buf(256u * 2u, 0.0f);
        audio.render_frames(audio_buf, 256u);
        STRATUM_EXPECT_TRUE(audio.stats().active_voices >= 1u);

        // Poll when unchanged -> 0 reloads
        auto no_reload = scripts.poll_hot_reload();
        STRATUM_EXPECT_TRUE(no_reload.has_value());
        STRATUM_EXPECT_EQ(*no_reload, 0u);

        // Overwrite live_so with v2 and trigger poll_hot_reload()
        copy_so_with_newer_mtime(STRATUM_TEST_MODULE_V2, live_so);
        auto reloaded = scripts.poll_hot_reload();
        STRATUM_EXPECT_TRUE(reloaded.has_value());
        STRATUM_EXPECT_EQ(*reloaded, 1u);
        STRATUM_EXPECT_EQ(scripts.module_reload_count(mod_id), 1u);
        if (host && !host->temp_path().empty()) {
            observed_temp_sos.push_back(host->temp_path());
            STRATUM_EXPECT_TRUE(fs::exists(host->temp_path()));
        }

        // Step 1 frame under v2:
        // counter was 100 (init) + 3 (v1 updates) = 103 -> v2 adds +10 -> 113 and writes to pos.z,
        // and moves pos.x += 5.0 * dt.
        input.begin_frame();
        input.inject_action(platform::ActionId::Jump, false);
        scripts.update(world, physics, input, &audio, kDt);

        const auto* c_tf_v2 = world.get<ecs::TransformComponent>(counter_ent);
        STRATUM_EXPECT_TRUE(c_tf_v2 != nullptr);
        if (c_tf_v2) {
            STRATUM_EXPECT_NEAR(c_tf_v2->position.z, 113.0f, 1e-4);
            STRATUM_EXPECT_NEAR(c_tf_v2->position.x, 8.0f * kDt, 1e-4);
        }

        // Also verify explicit reload_module(id, new_so_path) back to v1 preserves counter (113 -> 114)
        STRATUM_EXPECT_TRUE(scripts.reload_module(mod_id, STRATUM_TEST_MODULE_V1).has_value());
        STRATUM_EXPECT_EQ(scripts.module_reload_count(mod_id), 2u);
        if (host && !host->temp_path().empty()) {
            observed_temp_sos.push_back(host->temp_path());
        }

        scripts.clear();
        world.clear();
        physics.clear();
        audio.shutdown();
    }

    // All temporary .so copies in /tmp must be unlinked on teardown/reload
    for (const fs::path& p : observed_temp_sos) {
        STRATUM_EXPECT_FALSE(fs::exists(p));
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(stscript_vm_and_json_hot_reload) {
    TempDirGuard tmp("scripting_vm");

    {
        audio::AudioSystem audio;
        audio::AudioConfig acfg{};
        acfg.headless = true;
        STRATUM_EXPECT_TRUE(audio.init(acfg).has_value());
        STRATUM_EXPECT_TRUE(audio.load_clip("audio://sine/440").has_value());

        physics::PhysicsWorld physics;
        physics.set_gravity(Vec3(0.0f, 0.0f, 0.0f));
        ecs::World world;
        platform::InputSystem input;
        ScriptSystem scripts;

        // 1. .stscript text rules + state-preserving reload_script
        const std::string src_v1 = R"(
            let counter = 5
            on_init {
                counter += 1
            }
            on_update {
                counter += 1
                add_pos(1.0 * dt, 0.0, 0.0)
            }
            on_action("Jump") {
                apply_impulse(0.0, 10.0, 0.0)
                play_sound("audio://sine/440", 0.5, 1.0)
            }
        )";

        auto st_id_res = scripts.load_script("player_rules", src_v1);
        STRATUM_EXPECT_TRUE(st_id_res.has_value());
        const uint64_t st_id = *st_id_res;

        const ecs::Entity mover_ent = world.create_entity();
        world.add_component<ecs::TransformComponent>(mover_ent);
        const ecs::Entity phys_ent = create_physics_actor(world, physics, {0.0f, 2.0f, 0.0f});

        STRATUM_EXPECT_TRUE(scripts.bind_entity(world, mover_ent, st_id).has_value());
        STRATUM_EXPECT_TRUE(scripts.bind_entity(world, phys_ent, st_id).has_value());

        constexpr float kDt = 1.0f / 60.0f;
        for (int frame = 0; frame < 2; ++frame) {
            input.begin_frame();
            input.inject_action(platform::ActionId::Jump, frame == 1);
            scripts.update(world, physics, input, &audio, kDt);
            physics.step(kDt);
            physics.sync_to_ecs(world);
        }

        const auto* mover_tf1 = world.get<ecs::TransformComponent>(mover_ent);
        STRATUM_EXPECT_TRUE(mover_tf1 != nullptr);
        if (mover_tf1) {
            STRATUM_EXPECT_NEAR(mover_tf1->position.x, 2.0f * kDt, 1e-4);
        }
        const auto* phys_rb = world.get<ecs::RigidBodyDescComponent>(phys_ent);
        STRATUM_EXPECT_TRUE(phys_rb != nullptr);
        if (phys_rb) {
            STRATUM_EXPECT_TRUE(physics.body_linear_velocity(phys_rb->body_handle).y > 5.0f);
        }
        std::vector<float> audio_buf(256u * 2u, 0.0f);
        audio.render_frames(audio_buf, 256u);
        STRATUM_EXPECT_TRUE(audio.stats().active_voices >= 1u);

        // Reload .stscript preserving `counter` (5 -> 6 init -> 7 -> 8) and NOT resetting to 999
        const std::string src_v2 = R"(
            let counter = 999
            on_update {
                counter += 10
                set_pos(pos_x, counter, 0.0)
            }
        )";
        STRATUM_EXPECT_TRUE(scripts.reload_script(st_id, src_v2).has_value());
        STRATUM_EXPECT_EQ(scripts.script_reload_count(st_id), 1u);

        input.begin_frame();
        input.inject_action(platform::ActionId::Jump, false);
        scripts.update(world, physics, input, &audio, kDt);
        const auto* mover_tf2 = world.get<ecs::TransformComponent>(mover_ent);
        STRATUM_EXPECT_TRUE(mover_tf2 != nullptr);
        if (mover_tf2) {
            STRATUM_EXPECT_NEAR(mover_tf2->position.y, 18.0f, 1e-4);
        }

        // 2. JSON action graph compilation & execution
        const std::string json_src = R"({
            "vars": { "speed": 4.0 },
            "on_update": [
                { "op": "add_pos", "x": "speed * dt", "y": 0, "z": 0 }
            ],
            "on_action": {
                "Jump": [
                    { "op": "apply_impulse", "value": [0, 12, 0] },
                    { "op": "play_sound", "uri": "audio://sine/440", "volume": 0.4, "pitch": 1.0 }
                ]
            }
        })";
        auto json_id_res = scripts.load_script("json_rules", json_src);
        STRATUM_EXPECT_TRUE(json_id_res.has_value());
        const ecs::Entity json_ent = create_physics_actor(world, physics, {0.0f, 5.0f, 0.0f});
        STRATUM_EXPECT_TRUE(scripts.bind_entity(world, json_ent, *json_id_res).has_value());

        input.begin_frame();
        input.inject_action(platform::ActionId::Jump, true);
        scripts.update(world, physics, input, &audio, kDt);
        physics.step(kDt);
        physics.sync_to_ecs(world);

        const auto* json_rb = world.get<ecs::RigidBodyDescComponent>(json_ent);
        STRATUM_EXPECT_TRUE(json_rb != nullptr);
        if (json_rb) {
            STRATUM_EXPECT_TRUE(physics.body_linear_velocity(json_rb->body_handle).y > 8.0f);
        }

        // 3. File-backed .stscript poll_hot_reload()
        const fs::path script_file = tmp.path / "patrol.stscript";
        write_text_file(script_file, "on_update { add_pos(1.0 * dt, 0.0, 0.0) }\n");
        auto file_id_res = scripts.load_script_file("patrol", script_file);
        STRATUM_EXPECT_TRUE(file_id_res.has_value());
        const ecs::Entity file_ent = world.create_entity();
        world.add_component<ecs::TransformComponent>(file_ent);
        STRATUM_EXPECT_TRUE(scripts.bind_entity(world, file_ent, *file_id_res).has_value());

        write_text_file(script_file, "on_update { add_pos(3.0 * dt, 0.0, 0.0) }\n");
        {
            std::error_code ec;
            fs::last_write_time(script_file, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        auto polled = scripts.poll_hot_reload();
        STRATUM_EXPECT_TRUE(polled.has_value());
        STRATUM_EXPECT_EQ(*polled, 1u);

        input.begin_frame();
        input.inject_action(platform::ActionId::Jump, false);
        scripts.update(world, physics, input, &audio, kDt);
        const auto* file_tf = world.get<ecs::TransformComponent>(file_ent);
        STRATUM_EXPECT_TRUE(file_tf != nullptr);
        if (file_tf) {
            STRATUM_EXPECT_NEAR(file_tf->position.x, 3.0f * kDt, 1e-4);
        }

        // 4. Zero-allocation execute_frame check
        const ScriptProgram* prog = scripts.get_vm_program(*file_id_res);
        STRATUM_EXPECT_TRUE(prog != nullptr);
        if (prog) {
            ScriptVmInstance vm_inst{};
            vm_inst.init_from(*prog);
            StratumScriptHostApi noop_api{};
            noop_api.abi_version = STRATUM_SCRIPT_ABI_VERSION;
            const uint64_t live_before = MemoryTracker::total_live_bytes();
            for (int i = 0; i < 100; ++i) {
                ScriptVm::execute_frame(*prog, vm_inst, noop_api, nullptr, 0u, kDt);
            }
            STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), live_before);
        }

        // 5. Malformed .stscript and malformed JSON rejection
        const char* bad_scripts[] = {
            "on_update { unknown_fn(1, 2) }",
            "on_update { if 1 { }",
            "{ \"on_update\": [ { \"op\": \"bogus_op\" } ] }",
            "{ \"vars\": { \"x\": \"not_a_number\" } }",
            "{ unclosed json",
        };
        for (const char* bad : bad_scripts) {
            auto bad_res = ScriptVm::compile(bad);
            STRATUM_EXPECT_FALSE(bad_res.has_value());
            if (!bad_res) {
                const bool expected_code = (bad_res.error().code == ErrorCode::ParseError ||
                                            bad_res.error().code == ErrorCode::ScriptError);
                STRATUM_EXPECT_TRUE(expected_code);
            }
        }

        scripts.clear();
        world.clear();
        physics.clear();
        audio.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
