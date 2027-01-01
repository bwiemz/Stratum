// Verify header hygiene: window.hpp must coexist cleanly with Vulkan typedefs
// (simulating vk_abi.hpp being included in the same translation unit).
typedef struct VkInstance_T* VkInstance;
typedef struct VkSurfaceKHR_T* VkSurfaceKHR;

#include "stratum/platform/window.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/stats.hpp"

#include "stratum/core/memory.hpp"
#include "stratum/ecs/archetype.hpp"
#include "stratum/ecs/component.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::ecs;
using namespace stratum::platform;

namespace {

struct VelocityComp {
    float vx = 0.0f;
    float vy = 0.0f;
    float vz = 0.0f;
};

struct alignas(32) SimdAlignedComp {
    float lanes[8]{};
};

struct NonTrivialTracked {
    inline static std::atomic<int> live_count{0};
    std::string label;
    int value = 0;

    NonTrivialTracked() : label("default"), value(0) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }
    NonTrivialTracked(std::string s, int v) : label(std::move(s)), value(v) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }
    NonTrivialTracked(const NonTrivialTracked& o) : label(o.label), value(o.value) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }
    NonTrivialTracked(NonTrivialTracked&& o) noexcept
        : label(std::move(o.label)), value(o.value) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }
    NonTrivialTracked& operator=(const NonTrivialTracked&) = default;
    NonTrivialTracked& operator=(NonTrivialTracked&&) noexcept = default;
    ~NonTrivialTracked() {
        live_count.fetch_sub(1, std::memory_order_relaxed);
    }
};

} // namespace

STRATUM_TEST(ecs_entity_generations_and_recycling) {
    World world;
    STRATUM_EXPECT_FALSE(Entity::null().is_valid());
    STRATUM_EXPECT_EQ(world.alive_count(), 0u);

    Entity e1 = world.create_entity();
    Entity e2 = world.create_entity();
    STRATUM_EXPECT_TRUE(e1.is_valid());
    STRATUM_EXPECT_TRUE(e2.is_valid());
    STRATUM_EXPECT_NE(e1, e2);
    STRATUM_EXPECT_TRUE(world.is_alive(e1));
    STRATUM_EXPECT_TRUE(world.is_alive(e2));
    STRATUM_EXPECT_EQ(world.alive_count(), 2u);

    world.add_component<VelocityComp>(e1, VelocityComp{1.0f, 2.0f, 3.0f});
    world.destroy_entity(e1);

    STRATUM_EXPECT_FALSE(world.is_alive(e1));
    STRATUM_EXPECT_EQ(world.get<VelocityComp>(e1), nullptr);
    STRATUM_EXPECT_FALSE(world.has<VelocityComp>(e1));
    STRATUM_EXPECT_EQ(world.alive_count(), 1u);

    Entity e3 = world.create_entity();
    STRATUM_EXPECT_EQ(e3.index, e1.index);
    STRATUM_EXPECT_EQ(e3.generation, e1.generation + 1u);
    STRATUM_EXPECT_NE(e3, e1);
    STRATUM_EXPECT_TRUE(world.is_alive(e3));
    STRATUM_EXPECT_FALSE(world.is_alive(e1));

    world.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(ecs_16kb_chunk_layout_and_alignment) {
    STRATUM_EXPECT_EQ(kChunkSize, 16384u);
    STRATUM_EXPECT_NE(component_id<TransformComponent>(), component_id<VelocityComp>());
    STRATUM_EXPECT_EQ(component_id<TransformComponent>(), component_id<TransformComponent>());

    {
        World world;
        constexpr uint32_t kCount = 1000;
        std::vector<Entity> entities;
        entities.reserve(kCount);

        for (uint32_t i = 0; i < kCount; ++i) {
            Entity e = world.create_entity();
            TransformComponent tf{};
            tf.position = Float3{static_cast<float>(i), 0.0f, 0.0f};
            world.add_component<TransformComponent>(e, tf);
            world.add_component<SimdAlignedComp>(e, SimdAlignedComp{});
            entities.push_back(e);
        }

        // Verify chunk invariants across all chunks via each_chunk and entity_chunk
        size_t visited = 0;
        world.each_chunk<TransformComponent, SimdAlignedComp>(
            [&](std::span<Entity> ents,
                std::span<TransformComponent> tfs,
                std::span<SimdAlignedComp> simds) {
                STRATUM_EXPECT_EQ(ents.size(), tfs.size());
                STRATUM_EXPECT_EQ(ents.size(), simds.size());
                STRATUM_EXPECT_TRUE(!ents.empty());

                // Column alignments must be >= max(16, alignof(T))
                STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(tfs.data()) % 16u, 0u);
                STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(simds.data()) % 32u, 0u);

                const Chunk* chunk = world.entity_chunk(ents[0]);
                STRATUM_EXPECT_TRUE(chunk != nullptr);
                STRATUM_EXPECT_TRUE(chunk->capacity >= 1u);
                STRATUM_EXPECT_TRUE(chunk->byte_offset_of_last_byte <= kChunkSize);
                STRATUM_EXPECT_EQ(chunk->count, static_cast<uint32_t>(ents.size()));

                visited += ents.size();
            });

        STRATUM_EXPECT_EQ(visited, kCount);
        const TagStats ecs_stats = MemoryTracker::stats(MemoryTag::ECS);
        STRATUM_EXPECT_TRUE(ecs_stats.current_bytes > 0);
        STRATUM_EXPECT_EQ(ecs_stats.current_bytes % kChunkSize, 0u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::ECS).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(ecs_component_migration_nontrivial_and_queries) {
    NonTrivialTracked::live_count.store(0, std::memory_order_relaxed);

    {
        World world;
        Entity a = world.create_entity();
        Entity b = world.create_entity();
        Entity c = world.create_entity();

        world.add_component<NonTrivialTracked>(a, NonTrivialTracked{"alpha", 10});
        world.add_component<VelocityComp>(a, VelocityComp{1.0f, 0.0f, 0.0f});

        world.add_component<NonTrivialTracked>(b, NonTrivialTracked{"beta", 20});
        world.add_component<VelocityComp>(b, VelocityComp{2.0f, 0.0f, 0.0f});

        world.add_component<NonTrivialTracked>(c, NonTrivialTracked{"gamma", 30});

        STRATUM_EXPECT_EQ(NonTrivialTracked::live_count.load(), 3);

        // Migrate `c` by adding VelocityComp
        world.add_component<VelocityComp>(c, VelocityComp{3.0f, 0.0f, 0.0f});
        STRATUM_EXPECT_EQ(NonTrivialTracked::live_count.load(), 3);
        STRATUM_EXPECT_EQ(world.get<NonTrivialTracked>(c)->label, "gamma");
        STRATUM_EXPECT_EQ(world.get<NonTrivialTracked>(c)->value, 30);

        // Remove VelocityComp from `a`
        world.remove_component<VelocityComp>(a);
        STRATUM_EXPECT_FALSE(world.has<VelocityComp>(a));
        STRATUM_EXPECT_TRUE(world.has<NonTrivialTracked>(a));
        STRATUM_EXPECT_EQ(world.get<NonTrivialTracked>(a)->label, "alpha");
        STRATUM_EXPECT_EQ(NonTrivialTracked::live_count.load(), 3);

        // Const World query should only visit `b` and `c`
        const World& cworld = world;
        int sum = 0;
        cworld.each<NonTrivialTracked, VelocityComp>(
            [&](Entity, const NonTrivialTracked& nt, const VelocityComp& v) {
                sum += nt.value + static_cast<int>(v.vx);
            });
        STRATUM_EXPECT_EQ(sum, (20 + 2) + (30 + 3));

        world.destroy_entity(b);
        STRATUM_EXPECT_EQ(NonTrivialTracked::live_count.load(), 2);
    }

    STRATUM_EXPECT_EQ(NonTrivialTracked::live_count.load(), 0);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(ecs_standard_components_hierarchy_and_safety) {
    {
        World world;

        Entity root = world.create_entity();
        NameComponent nc{};
        nc.set_name("RootNode");
        world.add_component<NameComponent>(root, nc);
        STRATUM_EXPECT_EQ(world.get<NameComponent>(root)->view(), "RootNode");

        TransformComponent root_tf{};
        root_tf.position = Float3{10.0f, 0.0f, 0.0f};
        world.add_component<TransformComponent>(root, root_tf);

        Entity child = world.create_entity();
        TransformComponent child_tf{};
        child_tf.position = Float3{0.0f, 5.0f, 0.0f};
        child_tf.scale = Float3{2.0f, 2.0f, 2.0f};
        world.add_component<TransformComponent>(child, child_tf);
        attach_child(world, child, root);

        Entity grandchild = world.create_entity();
        TransformComponent gc_tf{};
        gc_tf.position = Float3{1.0f, 0.0f, 0.0f};
        world.add_component<TransformComponent>(grandchild, gc_tf);
        attach_child(world, grandchild, child);

        // Attach standard components to verify compilation & layout
        world.add_component<MaterialComponent>(grandchild);
        world.add_component<MeshRendererComponent>(grandchild);
        world.add_component<CameraComponent>(root);
        world.add_component<DirectionalLightComponent>(root);
        world.add_component<RigidBodyDescComponent>(child);
        world.add_component<ColliderDescComponent>(child);

        propagate_transforms(world);

        const auto* gc_res = world.get<TransformComponent>(grandchild);
        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].x, 12.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].y, 5.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].z, 0.0f, 1e-4f);

        // Move root only; grandchild should automatically update without dirty=true
        world.get<TransformComponent>(root)->position = Float3{-4.0f, 2.0f, 1.0f};
        world.get<TransformComponent>(root)->dirty = true;
        propagate_transforms(world);

        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].x, -2.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].y, 7.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].z, 1.0f, 1e-4f);

        // Destroy root -> child is cleanly unlinked and safe
        world.destroy_entity(root);
        STRATUM_EXPECT_FALSE(world.is_alive(root));
        STRATUM_EXPECT_EQ(world.get<HierarchyComponent>(child)->parent, Entity::null());

        world.get<TransformComponent>(child)->position = Float3{0.0f, 1.0f, 0.0f};
        world.get<TransformComponent>(child)->dirty = true;
        propagate_transforms(world);
        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].x, 2.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(gc_res->world_matrix.cols[3].y, 1.0f, 1e-4f);

        // Manually inject a stale dead parent & a cycle to verify cycle/dead-entity guards
        Entity dead_ent = world.create_entity();
        world.destroy_entity(dead_ent);
        world.get<HierarchyComponent>(child)->parent = dead_ent;
        world.get<TransformComponent>(child)->dirty = true;
        propagate_transforms(world);
        STRATUM_EXPECT_NEAR(world.get<TransformComponent>(child)->world_matrix.cols[3].y, 1.0f, 1e-4f);

        // Force cycle child <-> grandchild
        world.get<HierarchyComponent>(child)->parent = grandchild;
        world.get<HierarchyComponent>(grandchild)->parent = child;
        world.get<TransformComponent>(child)->dirty = true;
        propagate_transforms(world);
        STRATUM_EXPECT_TRUE(std::isfinite(world.get<TransformComponent>(child)->world_matrix.cols[3].x));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

// The engine, a game and a plugin may each be built with a different compiler. They share one world, so every compiler
// has to arrive at the same component ids.
STRATUM_TEST(component_ids_do_not_depend_on_the_compiler) {
    static_assert(detail::plain_type_name<TransformComponent>() == "stratum::ecs::TransformComponent");
    static_assert(detail::plain_type_name<int>() == "int");
    static_assert(component_id<TransformComponent>() == 0x23fd4f02u);
    static_assert(component_id<const TransformComponent&>() == component_id<TransformComponent>());
    static_assert(component_id<TransformComponent>() != component_id<MeshRendererComponent>());
    STRATUM_EXPECT_TRUE(detail::plain_type_name<VelocityComp>().ends_with("::VelocityComp"));
}

STRATUM_TEST(platform_headless_window_and_input_system) {
    PlatformWindow win;
    WindowDesc desc;
    desc.title = "StratumHeadlessTest";
    desc.width = 800;
    desc.height = 600;
    desc.headless = true;

    Status st = win.init(desc);
    STRATUM_EXPECT_TRUE(st.has_value());
    STRATUM_EXPECT_TRUE(win.is_initialized());
    STRATUM_EXPECT_TRUE(win.is_headless());
    STRATUM_EXPECT_EQ(win.width(), 800u);
    STRATUM_EXPECT_EQ(win.height(), 600u);
    STRATUM_EXPECT_FALSE(win.should_close());
    STRATUM_EXPECT_TRUE(win.get_vulkan_instance_extensions().empty());

    uint64_t surf = 0;
    STRATUM_EXPECT_FALSE(win.create_vulkan_surface(nullptr, &surf));

    // There is no cursor to capture without a window, and the state must not claim otherwise.
    win.set_mouse_captured(true);
    STRATUM_EXPECT_FALSE(win.is_mouse_captured());
    PlatformWindow never_opened;
    never_opened.set_mouse_captured(true);
    STRATUM_EXPECT_FALSE(never_opened.is_mouse_captured());

    InputSystem input;

    // Frame 1: press Jump and MoveRight
    input.begin_frame();
    win.poll_events(input);
    input.inject_action(ActionId::Jump, true);
    input.inject_action(ActionId::MoveRight, true);
    input.inject_axis(AxisId::LookX, 3.5f);
    input.inject_axis(AxisId::Zoom, -1.0f);

    STRATUM_EXPECT_TRUE(input.is_pressed(ActionId::Jump));
    STRATUM_EXPECT_TRUE(input.just_pressed(ActionId::Jump));
    STRATUM_EXPECT_FALSE(input.just_released(ActionId::Jump));
    STRATUM_EXPECT_NEAR(input.axis(AxisId::MoveX), 1.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(input.axis(AxisId::LookX), 3.5f, 1e-6f);
    STRATUM_EXPECT_NEAR(input.axis(AxisId::Zoom), -1.0f, 1e-6f);

    // Frame 2: hold Jump, LookX/Zoom must reset
    input.begin_frame();
    STRATUM_EXPECT_TRUE(input.is_pressed(ActionId::Jump));
    STRATUM_EXPECT_FALSE(input.just_pressed(ActionId::Jump));
    STRATUM_EXPECT_FALSE(input.just_released(ActionId::Jump));
    STRATUM_EXPECT_NEAR(input.axis(AxisId::LookX), 0.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(input.axis(AxisId::Zoom), 0.0f, 1e-6f);

    // Frame 3: release Jump
    input.begin_frame();
    input.inject_action(ActionId::Jump, false);
    STRATUM_EXPECT_FALSE(input.is_pressed(ActionId::Jump));
    STRATUM_EXPECT_FALSE(input.just_pressed(ActionId::Jump));
    STRATUM_EXPECT_TRUE(input.just_released(ActionId::Jump));

    // Frame 4: idle
    input.begin_frame();
    STRATUM_EXPECT_FALSE(input.just_released(ActionId::Jump));

    // SDL callback mapping check
    input.bind_key(ActionId::Custom0, 99);
    input.begin_frame();
    input.on_sdl_key(99, true, false);
    STRATUM_EXPECT_TRUE(input.just_pressed(ActionId::Custom0));
    input.on_sdl_mouse_button(1, true);
    STRATUM_EXPECT_TRUE(input.just_pressed(ActionId::Fire));
    input.on_sdl_mouse_motion(2.0f, -4.0f);
    STRATUM_EXPECT_NEAR(input.axis(AxisId::LookX), 2.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(input.axis(AxisId::LookY), -4.0f, 1e-6f);

    win.request_close();
    STRATUM_EXPECT_TRUE(win.should_close());
    win.shutdown();
    STRATUM_EXPECT_FALSE(win.is_initialized());
}

STRATUM_TEST(platform_process_memory_telemetry) {
    const ProcessMemoryStats stats = query_process_memory();
    STRATUM_EXPECT_TRUE(stats.rss_bytes > 0);
    STRATUM_EXPECT_TRUE(stats.peak_rss_bytes >= stats.rss_bytes);
    STRATUM_EXPECT_TRUE(stats.virtual_bytes >= stats.rss_bytes);
}

int main() {
    return run_all_tests();
}
