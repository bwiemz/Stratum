#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/reflection.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace stratum;
using namespace stratum::ecs;

namespace {

enum class TestMode : uint8_t {
    Idle = 0,
    Active = 1,
    Boost = 2
};

struct AllTypesTestComponent {
    bool flag_bool = false;
    int32_t count_i32 = -10;
    uint32_t count_u32 = 42u;
    int64_t big_i64 = -10000000000LL;
    uint64_t big_u64 = 10000000000ULL;
    float ratio_f32 = 0.5f;
    double precise_f64 = 3.1415926535;
    Float2 uv_f2{0.25f, 0.75f};
    Float3 offset_f3{1.0f, 2.0f, 3.0f};
    Float4 tint_f4{0.2f, 0.4f, 0.6f, 1.0f};
    Quat orient_q{0.0f, 0.0f, 0.0f, 1.0f};
    std::string label = "init";
    std::string mesh_uri = "proc://cube";
    TestMode mode = TestMode::Idle;
    uint32_t ability_flags = 1u;
    char fixed_tag[32] = "fixed_default";
    int32_t readonly_rev = 7;
};

ComponentTypeDesc build_all_types_desc() {
    ComponentBuilder<AllTypesTestComponent> b(
        "AllTypesTestComponent", "All Types Test", "Testing", 2u, "all_types_test");
    b.property("flag_bool", &AllTypesTestComponent::flag_bool, PropertyAttr{
        .display_name = "Flag Bool", .tooltip = "Boolean toggle"
    });
    b.property("count_i32", &AllTypesTestComponent::count_i32, PropertyAttr{
        .display_name = "Count I32", .has_range = true, .min_val = -100.0, .max_val = 100.0, .step = 1.0
    });
    b.property("count_u32", &AllTypesTestComponent::count_u32, PropertyAttr{
        .display_name = "Count U32", .has_range = true, .min_val = 0.0, .max_val = 500.0, .step = 1.0
    });
    b.property("big_i64", &AllTypesTestComponent::big_i64, PropertyAttr{
        .display_name = "Big I64"
    });
    b.property("big_u64", &AllTypesTestComponent::big_u64, PropertyAttr{
        .display_name = "Big U64"
    });
    b.property("ratio_f32", &AllTypesTestComponent::ratio_f32, PropertyAttr{
        .display_name = "Ratio F32", .replicated = true,
        .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.05
    });
    b.property("precise_f64", &AllTypesTestComponent::precise_f64, PropertyAttr{
        .display_name = "Precise F64",
        .has_range = true, .min_val = -1000.0, .max_val = 1000.0, .step = 0.001
    });
    b.property("uv_f2", &AllTypesTestComponent::uv_f2, PropertyAttr{
        .display_name = "UV F2", .has_range = true, .min_val = 0.0, .max_val = 4.0, .step = 0.1
    });
    b.property("offset_f3", &AllTypesTestComponent::offset_f3, PropertyAttr{
        .display_name = "Offset F3"
    });
    b.property("tint_f4", &AllTypesTestComponent::tint_f4, PropertyAttr{
        .display_name = "Tint F4", .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
    });
    b.property("orient_q", &AllTypesTestComponent::orient_q, PropertyAttr{
        .display_name = "Orientation Quat"
    });
    b.property("label", &AllTypesTestComponent::label, PropertyAttr{
        .display_name = "Label", .tooltip = "UTF-8 label string"
    });
    b.property("mesh_uri", &AllTypesTestComponent::mesh_uri, PropertyType::AssetUri, PropertyAttr{
        .display_name = "Mesh URI", .asset_filter = ".gltf;.glb;proc://"
    });
    b.property("mode", &AllTypesTestComponent::mode, PropertyType::Enum, PropertyAttr{
        .display_name = "Mode",
        .enum_entries = {{"Idle", 0, "Idle"}, {"Active", 1, "Active"}, {"Boost", 2, "Boost"}}
    });
    b.property("ability_flags", &AllTypesTestComponent::ability_flags, PropertyType::Flags, PropertyAttr{
        .display_name = "Ability Flags",
        .enum_entries = {{"Fly", 1, "Fly"}, {"Shield", 2, "Shield"}, {"Dash", 4, "Dash"}}
    });
    b.custom_property(
        "fixed_tag",
        PropertyType::String,
        offsetof(AllTypesTestComponent, fixed_tag),
        sizeof(AllTypesTestComponent::fixed_tag),
        [](const void* comp) -> Result<PropertyValue> {
            const auto* c = static_cast<const AllTypesTestComponent*>(comp);
            const size_t n = strnlen(c->fixed_tag, sizeof(c->fixed_tag));
            return PropertyValue::make_string(std::string(c->fixed_tag, n));
        },
        [](void* comp, const PropertyValue& val) -> Status {
            auto* c = static_cast<AllTypesTestComponent*>(comp);
            const std::string& s = val.as_string();
            const size_t n = std::min(s.size(), sizeof(c->fixed_tag) - 1u);
            if (n > 0u) std::memcpy(c->fixed_tag, s.data(), n);
            std::memset(c->fixed_tag + n, 0, sizeof(c->fixed_tag) - n);
            return {};
        },
        PropertyAttr{.display_name = "Fixed Tag", .tooltip = "Fixed char[32] buffer via custom getter/setter"});
    b.property("readonly_rev", &AllTypesTestComponent::readonly_rev, PropertyAttr{
        .display_name = "ReadOnly Rev",
        .read_only = true, .serializable = false, .inspectable = true
    });
    return b.build();
}

} // namespace

STRATUM_TEST(reflection_all_20_builtin_components_registered_and_world_roundtrip) {
    // Calling multiple times must be idempotent
    register_builtin_component_reflection();
    register_builtin_component_reflection();

    const TypeRegistry& reg = TypeRegistry::instance();
    static constexpr std::array<std::string_view, 21> kRequiredBuiltins = {
        "NameComponent",
        "TransformComponent",
        "MeshRendererComponent",
        "MaterialComponent",
        "CameraComponent",
        "DirectionalLightComponent",
        "PointLightComponent",
        "SpotLightComponent",
        "RigidBodyDescComponent",
        "ColliderDescComponent",
        "CharacterControllerComponent",
        "AudioSourceComponent",
        "ScriptComponent",
        "NavAgentComponent",
        "AiAgentComponent",
        "ParticleEmitterComponent",
        "ClothComponent",
        "HairComponent",
        "AtmosphereComponent",
        "VolumetricCloudComponent",
        "NetworkIdentityComponent"
    };

    STRATUM_EXPECT_TRUE(reg.builtin_types().size() >= kRequiredBuiltins.size());

    {
        World world;
        for (std::string_view cname : kRequiredBuiltins) {
            auto desc = reg.find_by_name(cname);
            STRATUM_EXPECT_TRUE(desc != nullptr);
            if (!desc) continue;

            STRATUM_EXPECT_EQ(desc->name, std::string(cname));
            STRATUM_EXPECT_FALSE(desc->display_name.empty());
            STRATUM_EXPECT_FALSE(desc->category.empty());
            STRATUM_EXPECT_NE(desc->component_type_id, 0u);
            STRATUM_EXPECT_FALSE(desc->properties.empty());
            STRATUM_EXPECT_FALSE(desc->is_plugin_component);

            // Find by ID and short_name must resolve to exact same canonical descriptor
            auto by_id = reg.find_by_id(desc->component_type_id);
            STRATUM_EXPECT_TRUE(by_id != nullptr && by_id->name == desc->name);
            if (!desc->short_name.empty()) {
                auto by_short = reg.find_by_name(desc->short_name);
                STRATUM_EXPECT_TRUE(by_short != nullptr && by_short->name == desc->name);
            }

            // World attach / has / get / JSON serialize -> deserialize / reset / remove
            Entity e = world.create_entity();
            STRATUM_EXPECT_FALSE(desc->has_on_entity(world, e));
            void* raw = desc->attach_default_to_world(world, e);
            STRATUM_EXPECT_TRUE(raw != nullptr);
            STRATUM_EXPECT_TRUE(desc->has_on_entity(world, e));
            STRATUM_EXPECT_EQ(desc->get_mut_on_entity(world, e), raw);
            STRATUM_EXPECT_EQ(desc->get_const_on_entity(world, e), raw);

            auto json_res = desc->to_json(raw, false);
            STRATUM_EXPECT_TRUE(json_res.has_value());
            if (json_res) {
                STRATUM_EXPECT_TRUE(json_res->starts_with("{") && json_res->ends_with("}"));
                Entity e2 = world.create_entity();
                void* raw2 = desc->attach_default_to_world(world, e2);
                STRATUM_EXPECT_TRUE(desc->from_json(raw2, *json_res, RangePolicy::Reject).has_value());
                auto json_res2 = desc->to_json(raw2, false);
                STRATUM_EXPECT_TRUE(json_res2.has_value());
                if (json_res2) {
                    STRATUM_EXPECT_EQ(*json_res, *json_res2);
                }
            }

            desc->reset_defaults(raw);
            desc->remove_from_entity(world, e);
            STRATUM_EXPECT_FALSE(desc->has_on_entity(world, e));
        }

        // Verify NameComponent fixed char[64] getter/setter roundtrip
        Entity ne = world.create_entity();
        auto ndesc = reg.find<NameComponent>();
        STRATUM_EXPECT_TRUE(ndesc != nullptr);
        if (ndesc) {
            void* nc = ndesc->attach_default_to_world(world, ne);
            STRATUM_EXPECT_TRUE(ndesc->set_property(nc, "name", PropertyValue::make_string("CitadelGuardian")).has_value());
            auto got = ndesc->get_property(nc, "name");
            STRATUM_EXPECT_TRUE(got.has_value() && got->as_string() == "CitadelGuardian");
            STRATUM_EXPECT_EQ(world.get<NameComponent>(ne)->view(), "CitadelGuardian");
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(reflection_all_15_property_types_json_validation_clamping_and_reset) {
    TypeRegistry& reg = TypeRegistry::instance();
    STRATUM_EXPECT_TRUE(reg.register_type(build_all_types_desc(), true).has_value());

    auto desc = reg.find_by_name("AllTypesTestComponent");
    STRATUM_EXPECT_TRUE(desc != nullptr);
    if (!desc) return;

    AllTypesTestComponent src{};
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "flag_bool", PropertyValue::make_bool(true)).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "count_i32", PropertyValue::make_int32(-45)).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "count_u32", PropertyValue::make_uint32(321u)).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "big_i64", PropertyValue::make_int64(-987654321012LL)).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "big_u64", PropertyValue::make_uint64(987654321012ULL)).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "ratio_f32", PropertyValue::make_float(0.75f)).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "precise_f64", PropertyValue::make_double(-42.125)).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "uv_f2", PropertyValue::make_float2(Float2{1.5f, 2.5f})).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "offset_f3", PropertyValue::make_float3(Float3{-4.0f, 8.5f, 12.25f})).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "tint_f4", PropertyValue::make_float4(Float4{0.9f, 0.5f, 0.25f, 0.8f})).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "orient_q", PropertyValue::make_quat(Quat{0.0f, 0.7071067f, 0.0f, 0.7071067f})).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "label", PropertyValue::make_string("Hero \"A\"\nLine2")).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "mesh_uri", PropertyValue::make_asset_uri("assets/hero.glb")).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "mode", PropertyValue::make_string("Boost")).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "ability_flags", PropertyValue::make_string("Fly|Dash")).has_value());
    STRATUM_EXPECT_TRUE(desc->set_property(&src, "fixed_tag", PropertyValue::make_string("relic_alpha")).has_value());

    STRATUM_EXPECT_EQ(src.mode, TestMode::Boost);
    STRATUM_EXPECT_EQ(src.ability_flags, 5u);

    // Full JSON serialize -> deserialize roundtrip across all 15 PropertyTypes
    auto json_res = desc->to_json(&src, false);
    STRATUM_EXPECT_TRUE(json_res.has_value());
    AllTypesTestComponent dst{};
    STRATUM_EXPECT_TRUE(desc->from_json(&dst, *json_res, RangePolicy::Reject).has_value());

    STRATUM_EXPECT_EQ(dst.flag_bool, src.flag_bool);
    STRATUM_EXPECT_EQ(dst.count_i32, src.count_i32);
    STRATUM_EXPECT_EQ(dst.count_u32, src.count_u32);
    STRATUM_EXPECT_EQ(dst.big_i64, src.big_i64);
    STRATUM_EXPECT_EQ(dst.big_u64, src.big_u64);
    STRATUM_EXPECT_NEAR(dst.ratio_f32, src.ratio_f32, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.precise_f64, src.precise_f64, 1e-9);
    STRATUM_EXPECT_NEAR(dst.uv_f2.x, src.uv_f2.x, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.uv_f2.y, src.uv_f2.y, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.offset_f3.x, src.offset_f3.x, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.offset_f3.y, src.offset_f3.y, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.offset_f3.z, src.offset_f3.z, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.tint_f4.x, src.tint_f4.x, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.tint_f4.w, src.tint_f4.w, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.orient_q.y, src.orient_q.y, 1e-5f);
    STRATUM_EXPECT_NEAR(dst.orient_q.w, src.orient_q.w, 1e-5f);
    STRATUM_EXPECT_EQ(dst.label, src.label);
    STRATUM_EXPECT_EQ(dst.mesh_uri, src.mesh_uri);
    STRATUM_EXPECT_EQ(dst.mode, src.mode);
    STRATUM_EXPECT_EQ(dst.ability_flags, src.ability_flags);
    STRATUM_EXPECT_EQ(std::string(dst.fixed_tag), std::string("relic_alpha"));
    // Read-only field remained untouched
    STRATUM_EXPECT_EQ(dst.readonly_rev, 7);

    // 1. Range clamping (Clamp default) vs strict rejection (Reject) + NaN/Inf rejection
    STRATUM_EXPECT_TRUE(desc->set_property(&dst, "ratio_f32", PropertyValue::make_float(5.0f), RangePolicy::Clamp).has_value());
    STRATUM_EXPECT_NEAR(dst.ratio_f32, 1.0f, 1e-6f);
    STRATUM_EXPECT_TRUE(desc->set_property(&dst, "count_i32", PropertyValue::make_int32(-999), RangePolicy::Clamp).has_value());
    STRATUM_EXPECT_EQ(dst.count_i32, -100);
    STRATUM_EXPECT_TRUE(desc->set_property(&dst, "uv_f2", PropertyValue::make_float2(Float2{-2.0f, 99.0f}), RangePolicy::Clamp).has_value());
    STRATUM_EXPECT_NEAR(dst.uv_f2.x, 0.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(dst.uv_f2.y, 4.0f, 1e-6f);

    auto rej_range = desc->set_property(&dst, "ratio_f32", PropertyValue::make_float(2.5f), RangePolicy::Reject);
    STRATUM_EXPECT_FALSE(rej_range.has_value());
    STRATUM_EXPECT_EQ(rej_range.error().code, ErrorCode::ValidationError);
    STRATUM_EXPECT_NEAR(dst.ratio_f32, 1.0f, 1e-6f); // unchanged

    auto rej_nan = desc->set_property(&dst, "ratio_f32", PropertyValue::make_float(std::numeric_limits<float>::quiet_NaN()), RangePolicy::Clamp);
    STRATUM_EXPECT_FALSE(rej_nan.has_value());
    STRATUM_EXPECT_EQ(rej_nan.error().code, ErrorCode::ValidationError);

    // 2. Enum validation (valid ordinal + invalid string + invalid ordinal rejected)
    STRATUM_EXPECT_TRUE(desc->set_property(&dst, "mode", PropertyValue::make_enum(1)).has_value());
    STRATUM_EXPECT_EQ(dst.mode, TestMode::Active);
    auto bad_enum_str = desc->set_property(&dst, "mode", PropertyValue::make_string("NonExistentMode"));
    STRATUM_EXPECT_FALSE(bad_enum_str.has_value());
    STRATUM_EXPECT_EQ(bad_enum_str.error().code, ErrorCode::ValidationError);
    auto bad_enum_ord = desc->set_property(&dst, "mode", PropertyValue::make_enum(99));
    STRATUM_EXPECT_FALSE(bad_enum_ord.has_value());
    STRATUM_EXPECT_EQ(dst.mode, TestMode::Active);

    // 3. Flags validation (out-of-mask bit & unknown token rejected)
    auto bad_flag_bits = desc->set_property(&dst, "ability_flags", PropertyValue::make_flags(0x80u));
    STRATUM_EXPECT_FALSE(bad_flag_bits.has_value());
    auto bad_flag_tok = desc->set_property(&dst, "ability_flags", PropertyValue::make_string("Fly|Teleport"));
    STRATUM_EXPECT_FALSE(bad_flag_tok.has_value());

    // 4. Read-only rejection on set_property, reset_property, AND deserialize_from_json
    auto ro_set = desc->set_property(&dst, "readonly_rev", PropertyValue::make_int32(99));
    STRATUM_EXPECT_FALSE(ro_set.has_value());
    STRATUM_EXPECT_EQ(ro_set.error().code, ErrorCode::ValidationError);
    STRATUM_EXPECT_EQ(dst.readonly_rev, 7);

    auto ro_rst = desc->reset_property(&dst, "readonly_rev");
    STRATUM_EXPECT_FALSE(ro_rst.has_value());

    auto ro_json = desc->from_json(&dst, "{\"ratio_f32\":0.2,\"readonly_rev\":42}", RangePolicy::Reject);
    STRATUM_EXPECT_FALSE(ro_json.has_value());
    STRATUM_EXPECT_EQ(ro_json.error().code, ErrorCode::ValidationError);
    STRATUM_EXPECT_NEAR(dst.ratio_f32, 1.0f, 1e-6f); // atomic JSON deserialization -> zero partial write!

    // 5. Unknown-field rejection on get_property, set_property, and deserialize_from_json
    auto unk_get = desc->get_property(&dst, "does_not_exist");
    STRATUM_EXPECT_FALSE(unk_get.has_value());
    auto unk_set = desc->set_property(&dst, "does_not_exist", PropertyValue::make_int32(1));
    STRATUM_EXPECT_FALSE(unk_set.has_value());
    STRATUM_EXPECT_EQ(unk_set.error().code, ErrorCode::ValidationError);
    auto unk_json = desc->from_json(&dst, "{\"ratio_f32\":0.3,\"bogus_field\":123}", RangePolicy::Reject);
    STRATUM_EXPECT_FALSE(unk_json.has_value());
    STRATUM_EXPECT_EQ(unk_json.error().code, ErrorCode::ValidationError);
    STRATUM_EXPECT_NEAR(dst.ratio_f32, 1.0f, 1e-6f); // zero partial mutation!

    // 6. Per-property reset and whole-component reset_defaults
    STRATUM_EXPECT_TRUE(desc->reset_property(&dst, "ratio_f32").has_value());
    STRATUM_EXPECT_NEAR(dst.ratio_f32, 0.5f, 1e-6f);
    STRATUM_EXPECT_EQ(dst.count_i32, -100); // other field untouched

    desc->reset_defaults(&dst);
    STRATUM_EXPECT_EQ(dst.count_i32, -10);
    STRATUM_EXPECT_EQ(dst.label, std::string("init"));
    STRATUM_EXPECT_EQ(dst.mode, TestMode::Idle);

    // 7. Dynamic unregister cleanup
    STRATUM_EXPECT_TRUE(reg.unregister_type("AllTypesTestComponent"));
    STRATUM_EXPECT_FALSE(reg.has_type("AllTypesTestComponent"));
    STRATUM_EXPECT_EQ(reg.find_by_name("all_types_test"), nullptr);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(reflection_thread_safe_concurrent_reads_and_dynamic_plugin_lifecycle) {
    TypeRegistry& reg = TypeRegistry::instance();
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reader_ops{0ULL};
    std::atomic<uint64_t> reader_errors{0ULL};

    constexpr int kReaderThreads = 8;
    std::vector<std::thread> readers;
    readers.reserve(kReaderThreads);
    for (int t = 0; t < kReaderThreads; ++t) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                auto mat = reg.find_by_name("MaterialComponent");
                if (!mat || mat->properties.empty()) {
                    reader_errors.fetch_add(1ULL, std::memory_order_relaxed);
                }
                auto all = reg.all_types();
                if (all.size() < 21u) {
                    reader_errors.fetch_add(1ULL, std::memory_order_relaxed);
                }
                if (auto dyn = reg.find_by_name("DynamicPluginPulse")) {
                    // Holding shared_ptr must stay completely valid even if writer unregisters concurrently!
                    if (dyn->plugin_name != "ConcurrentTestPlugin" || dyn->properties.size() != 1u) {
                        reader_errors.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                }
                reader_ops.fetch_add(1ULL, std::memory_order_relaxed);
            }
        });
    }

    // 60 rounds can be over before the system has started a single reader, so wait until one is at work
    const auto reader_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (reader_ops.load(std::memory_order_acquire) == 0ULL && std::chrono::steady_clock::now() < reader_deadline) {
        std::this_thread::yield();
    }

    // Writer thread repeatedly registers & unregisters a dynamic plugin component
    for (int iter = 0; iter < 60; ++iter) {
        ComponentTypeDesc plug{};
        plug.name = "DynamicPluginPulse";
        plug.display_name = "Dynamic Pulse";
        plug.category = "Plugin";
        plug.is_plugin_component = true;
        plug.plugin_name = "ConcurrentTestPlugin";
        PropertyMeta pm{};
        pm.name = "freq";
        pm.display_name = "Frequency";
        pm.type = PropertyType::Float;
        pm.has_range = true;
        pm.min_val = 0.1;
        pm.max_val = 60.0;
        pm.has_default = true;
        pm.default_value = PropertyValue::make_float(2.0f);
        plug.properties.push_back(std::move(pm));

        STRATUM_EXPECT_TRUE(reg.register_type(std::move(plug), true).has_value());
        STRATUM_EXPECT_TRUE(reg.has_type("DynamicPluginPulse"));
        const size_t removed = reg.unregister_by_plugin("ConcurrentTestPlugin");
        STRATUM_EXPECT_EQ(removed, 1u);
        STRATUM_EXPECT_FALSE(reg.has_type("DynamicPluginPulse"));
    }

    stop.store(true, std::memory_order_release);
    for (auto& th : readers) {
        th.join();
    }

    STRATUM_EXPECT_TRUE(reader_ops.load() > 0ULL);
    STRATUM_EXPECT_EQ(reader_errors.load(), 0ULL);
    STRATUM_EXPECT_FALSE(reg.has_type("DynamicPluginPulse"));
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(rank11_transform_dirty_flag_and_world_matrix_propagation) {
    {
        auto& reg = TypeRegistry::instance();
        auto desc = reg.find_by_name("TransformComponent");
        STRATUM_EXPECT_TRUE(desc != nullptr);
        if (!desc) return;

        World world;
        Entity e = world.create_entity();
        auto& tf = world.add_component<TransformComponent>(e);
        tf.position = Float3{0.0f, 0.0f, 0.0f};
        tf.rotation = Quat::identity();
        tf.scale = Float3{1.0f, 1.0f, 1.0f};
        tf.dirty = true;
        propagate_transforms(world);
        STRATUM_EXPECT_FALSE(tf.dirty);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[3].x, 0.0f, 1e-5f);

        // 1. set_property("position") marks dirty = true and propagates into world_matrix
        STRATUM_EXPECT_TRUE(desc->set_property(&tf, "position", PropertyValue::make_float3({3.0f, 4.0f, 5.0f})).has_value());
        STRATUM_EXPECT_TRUE(tf.dirty);
        propagate_transforms(world);
        STRATUM_EXPECT_FALSE(tf.dirty);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[3].x, 3.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[3].y, 4.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[3].z, 5.0f, 1e-5f);

        // 2. set_property("scale") marks dirty = true and propagates into world_matrix
        STRATUM_EXPECT_TRUE(desc->set_property(&tf, "scale", PropertyValue::make_float3({2.0f, 3.0f, 4.0f})).has_value());
        STRATUM_EXPECT_TRUE(tf.dirty);
        propagate_transforms(world);
        STRATUM_EXPECT_FALSE(tf.dirty);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[0].x, 2.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[1].y, 3.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[2].z, 4.0f, 1e-5f);

        // 3. set_property("rotation") marks dirty = true and rotates world_matrix basis
        const Quat q90 = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(90.0f));
        STRATUM_EXPECT_TRUE(desc->set_property(&tf, "rotation", PropertyValue::make_quat(q90)).has_value());
        STRATUM_EXPECT_TRUE(tf.dirty);
        propagate_transforms(world);
        STRATUM_EXPECT_FALSE(tf.dirty);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[0].x, 0.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[0].z, -2.0f, 1e-4f);

        // 4. from_json & reset_property also mark dirty = true
        STRATUM_EXPECT_TRUE(desc->from_json(&tf, R"({"position":[7.0, 8.0, 9.0]})").has_value());
        STRATUM_EXPECT_TRUE(tf.dirty);
        propagate_transforms(world);
        STRATUM_EXPECT_FALSE(tf.dirty);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[3].x, 7.0f, 1e-5f);

        STRATUM_EXPECT_TRUE(desc->reset_property(&tf, "position").has_value());
        STRATUM_EXPECT_TRUE(tf.dirty);
        propagate_transforms(world);
        STRATUM_EXPECT_NEAR(tf.world_matrix.cols[3].x, 0.0f, 1e-5f);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(rank11_int64_uint64_exact_json_and_overflow_safety) {
    {
        auto desc = build_all_types_desc();
        AllTypesTestComponent c{};

        // 1. Exact 64-bit integer JSON roundtrip (INT64_MAX, INT64_MIN, 2^53+1, UINT64_MAX)
        const std::array<int64_t, 5> i64_cases = {
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min(),
            9007199254740993LL,
            -9007199254740993LL,
            0LL
        };
        for (int64_t expected : i64_cases) {
            c.big_i64 = expected;
            auto j = desc.to_json(&c, false);
            STRATUM_EXPECT_TRUE(j.has_value());
            AllTypesTestComponent dst{};
            STRATUM_EXPECT_TRUE(desc.from_json(&dst, *j, RangePolicy::Reject).has_value());
            STRATUM_EXPECT_EQ(dst.big_i64, expected);
        }

        const std::array<uint64_t, 4> u64_cases = {
            std::numeric_limits<uint64_t>::max(),
            9007199254740993ULL,
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL,
            0ULL
        };
        for (uint64_t expected : u64_cases) {
            c.big_u64 = expected;
            auto j = desc.to_json(&c, false);
            STRATUM_EXPECT_TRUE(j.has_value());
            AllTypesTestComponent dst{};
            STRATUM_EXPECT_TRUE(desc.from_json(&dst, *j, RangePolicy::Reject).has_value());
            STRATUM_EXPECT_EQ(dst.big_u64, expected);
        }

        // 2. Overflow safety (UBSan float-cast-overflow clean under both Reject and Clamp)
        auto rej_i64_hi = desc.set_property(&c, "big_i64", PropertyValue::make_double(1e30), RangePolicy::Reject);
        STRATUM_EXPECT_FALSE(rej_i64_hi.has_value());
        STRATUM_EXPECT_EQ(rej_i64_hi.error().code, ErrorCode::ValidationError);

        auto rej_i64_lo = desc.set_property(&c, "big_i64", PropertyValue::make_double(-1e30), RangePolicy::Reject);
        STRATUM_EXPECT_FALSE(rej_i64_lo.has_value());

        auto rej_i64_u64max = desc.set_property(&c, "big_i64", PropertyValue::make_uint64(std::numeric_limits<uint64_t>::max()), RangePolicy::Reject);
        STRATUM_EXPECT_FALSE(rej_i64_u64max.has_value());

        STRATUM_EXPECT_TRUE(desc.set_property(&c, "big_i64", PropertyValue::make_double(1e30), RangePolicy::Clamp).has_value());
        STRATUM_EXPECT_EQ(c.big_i64, std::numeric_limits<int64_t>::max());

        STRATUM_EXPECT_TRUE(desc.set_property(&c, "big_i64", PropertyValue::make_double(-1e30), RangePolicy::Clamp).has_value());
        STRATUM_EXPECT_EQ(c.big_i64, std::numeric_limits<int64_t>::min());

        STRATUM_EXPECT_TRUE(desc.set_property(&c, "big_i64", PropertyValue::make_uint64(std::numeric_limits<uint64_t>::max()), RangePolicy::Clamp).has_value());
        STRATUM_EXPECT_EQ(c.big_i64, std::numeric_limits<int64_t>::max());

        auto rej_u64_hi = desc.set_property(&c, "big_u64", PropertyValue::make_double(1e30), RangePolicy::Reject);
        STRATUM_EXPECT_FALSE(rej_u64_hi.has_value());

        auto rej_u64_neg = desc.set_property(&c, "big_u64", PropertyValue::make_int64(-5), RangePolicy::Reject);
        STRATUM_EXPECT_FALSE(rej_u64_neg.has_value());

        STRATUM_EXPECT_TRUE(desc.set_property(&c, "big_u64", PropertyValue::make_double(1e30), RangePolicy::Clamp).has_value());
        STRATUM_EXPECT_EQ(c.big_u64, std::numeric_limits<uint64_t>::max());

        STRATUM_EXPECT_TRUE(desc.set_property(&c, "big_u64", PropertyValue::make_double(-1e30), RangePolicy::Clamp).has_value());
        STRATUM_EXPECT_EQ(c.big_u64, 0ULL);

        // Enum UInt64 > INT64_MAX rejected cleanly via both set_property and JSON
        auto bad_enum_u64 = desc.set_property(&c, "mode", PropertyValue::make_uint64(std::numeric_limits<uint64_t>::max()), RangePolicy::Clamp);
        STRATUM_EXPECT_FALSE(bad_enum_u64.has_value());
        STRATUM_EXPECT_EQ(bad_enum_u64.error().code, ErrorCode::ValidationError);

        auto bad_enum_json = desc.from_json(&c, R"({"mode": 18446744073709551615})", RangePolicy::Clamp);
        STRATUM_EXPECT_FALSE(bad_enum_json.has_value());
        STRATUM_EXPECT_EQ(bad_enum_json.error().code, ErrorCode::ValidationError);

        // 3. Exact 64-bit range enforcement above 2^53 (2^53+1 must NOT bypass max_val=2^53 via double rounding!)
        {
            PropertyMeta i64_ranged{};
            i64_ranged.name = "ranged_i64";
            i64_ranged.type = PropertyType::Int64;
            i64_ranged.has_range = true;
            i64_ranged.min_val = 0.0;
            i64_ranged.max_val = 9007199254740992.0; // exact 2^53
            auto rej_2p53p1 = validate_and_coerce_property_value(
                i64_ranged, PropertyValue::make_int64(9007199254740993LL), RangePolicy::Reject);
            STRATUM_EXPECT_FALSE(rej_2p53p1.has_value());
            auto clmp_2p53p1 = validate_and_coerce_property_value(
                i64_ranged, PropertyValue::make_int64(9007199254740993LL), RangePolicy::Clamp);
            STRATUM_EXPECT_TRUE(clmp_2p53p1.has_value() && clmp_2p53p1->as_int64() == 9007199254740992LL);
        }

        // 4. Unregistered PropertyMeta with invalid range or huge double range never triggers std::clamp / float-cast UB
        {
            PropertyMeta inverted{};
            inverted.name = "inv_f";
            inverted.type = PropertyType::Float;
            inverted.has_range = true;
            inverted.min_val = 10.0;
            inverted.max_val = 2.0;
            auto inv_res = validate_and_coerce_property_value(inverted, PropertyValue::make_float(5.0f), RangePolicy::Clamp);
            STRATUM_EXPECT_FALSE(inv_res.has_value());
            STRATUM_EXPECT_EQ(inv_res.error().code, ErrorCode::ValidationError);

            PropertyMeta huge_f3{};
            huge_f3.name = "huge_f3";
            huge_f3.type = PropertyType::Float3;
            huge_f3.has_range = true;
            huge_f3.min_val = 1e300;
            huge_f3.max_val = 2e300;
            auto huge_res = validate_and_coerce_property_value(
                huge_f3, PropertyValue::make_float3(Float3{1.0f, 2.0f, 3.0f}), RangePolicy::Clamp);
            STRATUM_EXPECT_TRUE(huge_res.has_value());
            if (huge_res) {
                STRATUM_EXPECT_TRUE(std::isfinite(huge_res->as_float3().x));
            }
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(rank11_registry_range_validation_and_alias_collision_safety) {
    {
        auto& reg = TypeRegistry::instance();

        // 1. Invalid property descriptors rejected cleanly by register_type
        {
            ComponentTypeDesc bad_range{};
            bad_range.name = "BadRangeComp";
            PropertyMeta pm{};
            pm.name = "x";
            pm.type = PropertyType::Float;
            pm.has_range = true;
            pm.min_val = 10.0;
            pm.max_val = 5.0;
            bad_range.properties.push_back(pm);
            auto st = reg.register_type(std::move(bad_range));
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
            STRATUM_EXPECT_FALSE(reg.has_type("BadRangeComp"));
        }
        {
            ComponentTypeDesc nan_range{};
            nan_range.name = "NanRangeComp";
            PropertyMeta pm{};
            pm.name = "x";
            pm.type = PropertyType::Float;
            pm.has_range = true;
            pm.min_val = std::numeric_limits<double>::quiet_NaN();
            pm.max_val = 1.0;
            nan_range.properties.push_back(pm);
            auto st = reg.register_type(std::move(nan_range));
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
        }
        {
            ComponentTypeDesc bad_step{};
            bad_step.name = "BadStepComp";
            PropertyMeta pm{};
            pm.name = "x";
            pm.type = PropertyType::Float;
            pm.step = -0.5;
            bad_step.properties.push_back(pm);
            auto st = reg.register_type(std::move(bad_step));
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
        }
        {
            ComponentTypeDesc dup_prop{};
            dup_prop.name = "DupPropComp";
            PropertyMeta pm{};
            pm.name = "x";
            pm.type = PropertyType::Float;
            dup_prop.properties.push_back(pm);
            dup_prop.properties.push_back(pm);
            auto st = reg.register_type(std::move(dup_prop));
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
        }

        // 2. Ownership-checked secondary index erasures: unregistering A must NOT clobber B's shared alias/id
        const ComponentId shared_id = 0x77771234u;
        ComponentTypeDesc comp_a{};
        comp_a.name = "CollisionTestCompA";
        comp_a.short_name = "shared_collision_alias";
        comp_a.component_type_id = shared_id;
        comp_a.is_plugin_component = true;
        comp_a.plugin_name = "CollisionPlugA";
        STRATUM_EXPECT_TRUE(reg.register_type(std::move(comp_a)).has_value());

        ComponentTypeDesc comp_b{};
        comp_b.name = "CollisionTestCompB";
        comp_b.short_name = "shared_collision_alias";
        comp_b.component_type_id = shared_id;
        comp_b.is_plugin_component = true;
        comp_b.plugin_name = "CollisionPlugB";
        STRATUM_EXPECT_TRUE(reg.register_type(std::move(comp_b)).has_value());

        // Unregister A -> B must STILL own shared_collision_alias and shared_id!
        STRATUM_EXPECT_TRUE(reg.unregister_type("CollisionTestCompA"));
        auto by_alias = reg.find_by_name("shared_collision_alias");
        STRATUM_EXPECT_TRUE(by_alias != nullptr && by_alias->name == "CollisionTestCompB");
        auto by_id = reg.find_by_id(shared_id);
        STRATUM_EXPECT_TRUE(by_id != nullptr && by_id->name == "CollisionTestCompB");

        // Same collision safety via unregister_by_plugin(): re-register A, re-claim with C, unregister A by plugin -> C intact!
        ComponentTypeDesc comp_a2{};
        comp_a2.name = "CollisionTestCompA2";
        comp_a2.short_name = "shared_collision_alias";
        comp_a2.component_type_id = shared_id;
        comp_a2.is_plugin_component = true;
        comp_a2.plugin_name = "CollisionPlugA2";
        STRATUM_EXPECT_TRUE(reg.register_type(std::move(comp_a2)).has_value());

        ComponentTypeDesc comp_c{};
        comp_c.name = "CollisionTestCompC";
        comp_c.short_name = "shared_collision_alias";
        comp_c.component_type_id = shared_id;
        comp_c.is_plugin_component = true;
        comp_c.plugin_name = "CollisionPlugC";
        STRATUM_EXPECT_TRUE(reg.register_type(std::move(comp_c)).has_value());

        STRATUM_EXPECT_EQ(reg.unregister_by_plugin("CollisionPlugA2"), 1u);
        auto by_alias2 = reg.find_by_name("shared_collision_alias");
        STRATUM_EXPECT_TRUE(by_alias2 != nullptr && by_alias2->name == "CollisionTestCompC");
        auto by_id2 = reg.find_by_id(shared_id);
        STRATUM_EXPECT_TRUE(by_id2 != nullptr && by_id2->name == "CollisionTestCompC");

        // Unregister remaining collision test plugins cleanly
        STRATUM_EXPECT_EQ(reg.unregister_by_plugin("CollisionPlugB"), 1u);
        STRATUM_EXPECT_EQ(reg.unregister_by_plugin("CollisionPlugC"), 1u);
        STRATUM_EXPECT_TRUE(reg.find_by_name("shared_collision_alias") == nullptr);
        STRATUM_EXPECT_TRUE(reg.find_by_id(shared_id) == nullptr);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

int main() {
    return run_all_tests();
}
