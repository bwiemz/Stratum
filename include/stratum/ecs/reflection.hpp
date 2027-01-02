#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/component.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stratum::ecs {

enum class PropertyType : uint8_t {
    Bool = 0,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float,
    Double,
    Float2,
    Float3,
    Float4,
    Quat,
    String,
    AssetUri,
    Enum,
    Flags
};

[[nodiscard]] constexpr std::string_view property_type_to_string(PropertyType t) noexcept {
    switch (t) {
        case PropertyType::Bool:     return "Bool";
        case PropertyType::Int32:    return "Int32";
        case PropertyType::UInt32:   return "UInt32";
        case PropertyType::Int64:    return "Int64";
        case PropertyType::UInt64:   return "UInt64";
        case PropertyType::Float:    return "Float";
        case PropertyType::Double:   return "Double";
        case PropertyType::Float2:   return "Float2";
        case PropertyType::Float3:   return "Float3";
        case PropertyType::Float4:   return "Float4";
        case PropertyType::Quat:     return "Quat";
        case PropertyType::String:   return "String";
        case PropertyType::AssetUri: return "AssetUri";
        case PropertyType::Enum:     return "Enum";
        case PropertyType::Flags:    return "Flags";
    }
    return "Unknown";
}

[[nodiscard]] std::optional<PropertyType> property_type_from_string(std::string_view s) noexcept;

enum class PropertyFlags : uint32_t {
    None         = 0u,
    ReadOnly     = 1u << 0,
    Serializable = 1u << 1,
    Inspectable  = 1u << 2,
    Replicated   = 1u << 3
};

[[nodiscard]] constexpr PropertyFlags operator|(PropertyFlags a, PropertyFlags b) noexcept {
    return static_cast<PropertyFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

[[nodiscard]] constexpr PropertyFlags operator&(PropertyFlags a, PropertyFlags b) noexcept {
    return static_cast<PropertyFlags>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

constexpr PropertyFlags& operator|=(PropertyFlags& a, PropertyFlags b) noexcept {
    a = a | b;
    return a;
}

[[nodiscard]] constexpr bool has_property_flag(PropertyFlags flags, PropertyFlags bit) noexcept {
    return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(bit)) != 0u;
}

enum class RangePolicy : uint8_t {
    Clamp = 0,  // Clamps finite out-of-range numeric values to [min_val, max_val]; always rejects NaN/Inf.
    Reject = 1  // Rejects out-of-range numeric values with ErrorCode::ValidationError.
};

struct EnumEntry {
    std::string name;
    int64_t value = 0;
    std::string display_name;

    bool operator==(const EnumEntry&) const = default;
};

struct PropertyValue {
    PropertyType type = PropertyType::Bool;
    bool bool_val = false;
    int64_t int_val = 0;
    uint64_t uint_val = 0u;
    double double_val = 0.0;
    Float4 vec_val{0.0f, 0.0f, 0.0f, 0.0f};
    std::string string_val;

    [[nodiscard]] static PropertyValue make_bool(bool v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Bool;
        pv.bool_val = v;
        return pv;
    }
    [[nodiscard]] static PropertyValue make_int32(int32_t v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Int32;
        pv.int_val = static_cast<int64_t>(v);
        return pv;
    }
    [[nodiscard]] static PropertyValue make_uint32(uint32_t v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::UInt32;
        pv.uint_val = static_cast<uint64_t>(v);
        return pv;
    }
    [[nodiscard]] static PropertyValue make_int64(int64_t v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Int64;
        pv.int_val = v;
        return pv;
    }
    [[nodiscard]] static PropertyValue make_uint64(uint64_t v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::UInt64;
        pv.uint_val = v;
        return pv;
    }
    [[nodiscard]] static PropertyValue make_float(float v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Float;
        pv.double_val = static_cast<double>(v);
        return pv;
    }
    [[nodiscard]] static PropertyValue make_double(double v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Double;
        pv.double_val = v;
        return pv;
    }
    [[nodiscard]] static PropertyValue make_float2(Float2 v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Float2;
        pv.vec_val = Float4{v.x, v.y, 0.0f, 0.0f};
        return pv;
    }
    [[nodiscard]] static PropertyValue make_float3(Float3 v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Float3;
        pv.vec_val = Float4{v.x, v.y, v.z, 0.0f};
        return pv;
    }
    [[nodiscard]] static PropertyValue make_float4(Float4 v) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Float4;
        pv.vec_val = v;
        return pv;
    }
    [[nodiscard]] static PropertyValue make_quat(Quat q) noexcept {
        PropertyValue pv{};
        pv.type = PropertyType::Quat;
        pv.vec_val = Float4{q.x, q.y, q.z, q.w};
        return pv;
    }
    [[nodiscard]] static PropertyValue make_string(std::string s) {
        PropertyValue pv{};
        pv.type = PropertyType::String;
        pv.string_val = std::move(s);
        return pv;
    }
    [[nodiscard]] static PropertyValue make_asset_uri(std::string uri) {
        PropertyValue pv{};
        pv.type = PropertyType::AssetUri;
        pv.string_val = std::move(uri);
        return pv;
    }
    [[nodiscard]] static PropertyValue make_enum(int64_t v, std::string symbolic = {}) {
        PropertyValue pv{};
        pv.type = PropertyType::Enum;
        pv.int_val = v;
        pv.string_val = std::move(symbolic);
        return pv;
    }
    [[nodiscard]] static PropertyValue make_flags(uint64_t mask, std::string symbolic = {}) {
        PropertyValue pv{};
        pv.type = PropertyType::Flags;
        pv.uint_val = mask;
        pv.string_val = std::move(symbolic);
        return pv;
    }

    [[nodiscard]] bool as_bool() const noexcept { return bool_val; }
    [[nodiscard]] int32_t as_int32() const noexcept { return static_cast<int32_t>(int_val); }
    [[nodiscard]] uint32_t as_uint32() const noexcept { return static_cast<uint32_t>(uint_val); }
    [[nodiscard]] int64_t as_int64() const noexcept { return int_val; }
    [[nodiscard]] uint64_t as_uint64() const noexcept { return uint_val; }
    [[nodiscard]] float as_float() const noexcept { return static_cast<float>(double_val); }
    [[nodiscard]] double as_double() const noexcept { return double_val; }
    [[nodiscard]] Float2 as_float2() const noexcept { return Float2{vec_val.x, vec_val.y}; }
    [[nodiscard]] Float3 as_float3() const noexcept { return Float3{vec_val.x, vec_val.y, vec_val.z}; }
    [[nodiscard]] Float4 as_float4() const noexcept { return vec_val; }
    [[nodiscard]] Quat as_quat() const noexcept { return Quat{vec_val.x, vec_val.y, vec_val.z, vec_val.w}; }
    [[nodiscard]] const std::string& as_string() const noexcept { return string_val; }

    [[nodiscard]] bool operator==(const PropertyValue& rhs) const noexcept {
        if (type != rhs.type) return false;
        switch (type) {
            case PropertyType::Bool:     return bool_val == rhs.bool_val;
            case PropertyType::Int32:
            case PropertyType::Int64:    return int_val == rhs.int_val;
            case PropertyType::UInt32:
            case PropertyType::UInt64:   return uint_val == rhs.uint_val;
            case PropertyType::Float:
            case PropertyType::Double:   return double_val == rhs.double_val;
            case PropertyType::Float2:   return vec_val.x == rhs.vec_val.x && vec_val.y == rhs.vec_val.y;
            case PropertyType::Float3:   return vec_val.x == rhs.vec_val.x && vec_val.y == rhs.vec_val.y && vec_val.z == rhs.vec_val.z;
            case PropertyType::Float4:
            case PropertyType::Quat:     return vec_val == rhs.vec_val;
            case PropertyType::String:
            case PropertyType::AssetUri: return string_val == rhs.string_val;
            case PropertyType::Enum:     return int_val == rhs.int_val;
            case PropertyType::Flags:    return uint_val == rhs.uint_val;
        }
        return false;
    }
};

using PropertyGetterFn = std::function<Result<PropertyValue>(const void* comp)>;
using PropertySetterFn = std::function<Status(void* comp, const PropertyValue& value)>;

struct PropertyAttr {
    std::string display_name{};
    std::string category{};
    std::string tooltip{};
    bool read_only = false;
    bool serializable = true;
    bool inspectable = true;
    bool replicated = false;
    bool has_range = false;
    double min_val = 0.0;
    double max_val = 0.0;
    double step = 0.1;
    std::vector<EnumEntry> enum_entries{};
    std::string asset_filter{};
};

struct PropertyMeta {
    std::string name;
    std::string display_name;
    std::string category;
    std::string tooltip;
    PropertyType type = PropertyType::Float;
    size_t offset = 0u;
    size_t size = 0u;

    bool read_only = false;
    bool serializable = true;
    bool inspectable = true;
    bool replicated = false;

    bool has_range = false;
    double min_val = 0.0;
    double max_val = 0.0;
    double step = 0.1;

    std::vector<EnumEntry> enum_entries;
    std::string asset_filter;
    bool has_default = false;
    PropertyValue default_value{};

    PropertyGetterFn getter;
    PropertySetterFn setter;

    [[nodiscard]] PropertyFlags flags() const noexcept {
        PropertyFlags f = PropertyFlags::None;
        if (read_only) f |= PropertyFlags::ReadOnly;
        if (serializable) f |= PropertyFlags::Serializable;
        if (inspectable) f |= PropertyFlags::Inspectable;
        if (replicated) f |= PropertyFlags::Replicated;
        return f;
    }

    void set_flags(PropertyFlags f) noexcept {
        read_only = has_property_flag(f, PropertyFlags::ReadOnly);
        serializable = has_property_flag(f, PropertyFlags::Serializable);
        inspectable = has_property_flag(f, PropertyFlags::Inspectable);
        replicated = has_property_flag(f, PropertyFlags::Replicated);
    }

    [[nodiscard]] std::string_view enum_name_for(int64_t val) const noexcept {
        for (const EnumEntry& e : enum_entries) {
            if (e.value == val) {
                return e.name;
            }
        }
        return {};
    }
};

// Validates, coerces (e.g. string -> Enum, int -> float, etc.), and clamps/checks range
// according to `meta` and `range_policy`. Single source of truth used by ComponentTypeDesc,
// Scene, MCP, PluginManager, and Editor Inspector.
[[nodiscard]] Result<PropertyValue> validate_and_coerce_property_value(
    const PropertyMeta& meta,
    const PropertyValue& input,
    RangePolicy range_policy = RangePolicy::Clamp,
    bool check_read_only = true);

struct ComponentTypeDesc {
    std::string name;
    std::string short_name;
    std::string display_name;
    std::string category;
    uint32_t version = 1u;
    ComponentId component_type_id = 0u;
    ComponentMeta component_meta{};
    bool is_plugin_component = false;
    std::string plugin_name;
    std::string schema_json;

    std::vector<PropertyMeta> properties;

    std::function<Result<std::string>(const void* comp, bool include_read_only)> serialize_to_json;
    std::function<Status(void* comp, std::string_view json_text, RangePolicy range_policy)> deserialize_from_json;
    std::function<void(void* comp)> reset_defaults;

    std::function<void*(World& world, Entity e)> attach_default_to_world;
    std::function<bool(const World& world, Entity e)> has_on_entity;
    std::function<void(World& world, Entity e)> remove_from_entity;
    std::function<void*(World& world, Entity e)> get_mut_on_entity;
    std::function<const void*(const World& world, Entity e)> get_const_on_entity;

    [[nodiscard]] const PropertyMeta* find_property(std::string_view prop_name) const noexcept;
    [[nodiscard]] Result<PropertyValue> get_property(const void* comp, std::string_view prop_name) const;
    [[nodiscard]] Status set_property(void* comp,
                                      std::string_view prop_name,
                                      const PropertyValue& value,
                                      RangePolicy range_policy = RangePolicy::Clamp) const;
    [[nodiscard]] Status reset_property(void* comp, std::string_view prop_name) const;

    [[nodiscard]] Result<std::string> to_json(const void* comp, bool include_read_only = false) const;
    [[nodiscard]] Status from_json(void* comp,
                                   std::string_view json_text,
                                   RangePolicy range_policy = RangePolicy::Clamp) const;
};

// Default reflection-driven JSON serialization & deserialization helpers
// (pure CPU, zero external dependencies).
[[nodiscard]] Result<std::string> default_serialize_component_json(
    const ComponentTypeDesc& desc,
    const void* comp,
    bool include_read_only = false);

[[nodiscard]] Status default_deserialize_component_json(
    const ComponentTypeDesc& desc,
    void* comp,
    std::string_view json_text,
    RangePolicy range_policy = RangePolicy::Clamp);

namespace detail {

template <typename T>
[[nodiscard]] constexpr PropertyType deduce_property_type() noexcept {
    using CleanT = std::remove_cvref_t<T>;
    if constexpr (std::is_same_v<CleanT, bool>) return PropertyType::Bool;
    else if constexpr (std::is_same_v<CleanT, int32_t>) return PropertyType::Int32;
    else if constexpr (std::is_same_v<CleanT, uint32_t>) return PropertyType::UInt32;
    else if constexpr (std::is_same_v<CleanT, int64_t>) return PropertyType::Int64;
    else if constexpr (std::is_same_v<CleanT, uint64_t>) return PropertyType::UInt64;
    else if constexpr (std::is_same_v<CleanT, float>) return PropertyType::Float;
    else if constexpr (std::is_same_v<CleanT, double>) return PropertyType::Double;
    else if constexpr (std::is_same_v<CleanT, Float2>) return PropertyType::Float2;
    else if constexpr (std::is_same_v<CleanT, Float3>) return PropertyType::Float3;
    else if constexpr (std::is_same_v<CleanT, Float4>) return PropertyType::Float4;
    else if constexpr (std::is_same_v<CleanT, Quat>) return PropertyType::Quat;
    else if constexpr (std::is_same_v<CleanT, std::string>) return PropertyType::String;
    else if constexpr (std::is_enum_v<CleanT>) return PropertyType::Enum;
    else if constexpr (std::is_integral_v<CleanT> && std::is_signed_v<CleanT>) return PropertyType::Int32;
    else if constexpr (std::is_integral_v<CleanT> && std::is_unsigned_v<CleanT>) return PropertyType::UInt32;
    else {
        static_assert(!std::is_same_v<CleanT, CleanT>, "Unsupported member type for ComponentBuilder::property");
        return PropertyType::Float;
    }
}

template <typename MemberT>
[[nodiscard]] PropertyValue read_member_value(const MemberT& member, PropertyType type) {
    using CleanT = std::remove_cvref_t<MemberT>;
    if constexpr (std::is_same_v<CleanT, bool>) {
        return PropertyValue::make_bool(member);
    } else if constexpr (std::is_same_v<CleanT, Float2>) {
        return PropertyValue::make_float2(member);
    } else if constexpr (std::is_same_v<CleanT, Float3>) {
        return PropertyValue::make_float3(member);
    } else if constexpr (std::is_same_v<CleanT, Float4>) {
        return PropertyValue::make_float4(member);
    } else if constexpr (std::is_same_v<CleanT, Quat>) {
        return PropertyValue::make_quat(member);
    } else if constexpr (std::is_same_v<CleanT, std::string>) {
        return (type == PropertyType::AssetUri)
            ? PropertyValue::make_asset_uri(member)
            : PropertyValue::make_string(member);
    } else if constexpr (std::is_same_v<CleanT, float>) {
        return PropertyValue::make_float(member);
    } else if constexpr (std::is_same_v<CleanT, double>) {
        return PropertyValue::make_double(member);
    } else if constexpr (std::is_enum_v<CleanT>) {
        return PropertyValue::make_enum(static_cast<int64_t>(member));
    } else if constexpr (std::is_integral_v<CleanT>) {
        if (type == PropertyType::Enum) {
            return PropertyValue::make_enum(static_cast<int64_t>(member));
        }
        if (type == PropertyType::Flags) {
            return PropertyValue::make_flags(static_cast<uint64_t>(member));
        }
        if constexpr (std::is_same_v<CleanT, int64_t>) {
            return PropertyValue::make_int64(member);
        } else if constexpr (std::is_same_v<CleanT, uint64_t>) {
            return PropertyValue::make_uint64(member);
        } else if constexpr (std::is_signed_v<CleanT>) {
            return PropertyValue::make_int32(static_cast<int32_t>(member));
        } else {
            return PropertyValue::make_uint32(static_cast<uint32_t>(member));
        }
    } else {
        return PropertyValue{};
    }
}

template <typename MemberT>
[[nodiscard]] Status write_member_value(MemberT& member, const PropertyValue& pv) {
    using CleanT = std::remove_cvref_t<MemberT>;
    if constexpr (std::is_same_v<CleanT, bool>) {
        member = pv.as_bool();
    } else if constexpr (std::is_same_v<CleanT, Float2>) {
        member = pv.as_float2();
    } else if constexpr (std::is_same_v<CleanT, Float3>) {
        member = pv.as_float3();
    } else if constexpr (std::is_same_v<CleanT, Float4>) {
        member = pv.as_float4();
    } else if constexpr (std::is_same_v<CleanT, Quat>) {
        member = pv.as_quat();
    } else if constexpr (std::is_same_v<CleanT, std::string>) {
        member = pv.as_string();
    } else if constexpr (std::is_same_v<CleanT, float>) {
        member = pv.as_float();
    } else if constexpr (std::is_same_v<CleanT, double>) {
        member = pv.as_double();
    } else if constexpr (std::is_enum_v<CleanT>) {
        member = static_cast<CleanT>(pv.as_int64());
    } else if constexpr (std::is_integral_v<CleanT>) {
        if (pv.type == PropertyType::Enum) {
            member = static_cast<CleanT>(pv.as_int64());
        } else if (pv.type == PropertyType::Flags) {
            member = static_cast<CleanT>(pv.as_uint64());
        } else if constexpr (std::is_signed_v<CleanT>) {
            member = static_cast<CleanT>(pv.as_int64());
        } else {
            member = static_cast<CleanT>(pv.as_uint64());
        }
    }
    return {};
}

} // namespace detail

// Clean C++23 declarative component reflection builder (zero macro bloat).
template <typename Comp>
class ComponentBuilder {
public:
    explicit ComponentBuilder(std::string name,
                              std::string display_name = {},
                              std::string category = "Core",
                              uint32_t version = 1u,
                              std::string short_name = {}) {
        desc_.name = std::move(name);
        desc_.display_name = display_name.empty() ? desc_.name : std::move(display_name);
        desc_.category = std::move(category);
        desc_.version = version;
        desc_.short_name = std::move(short_name);
        desc_.component_type_id = component_id<Comp>();
        desc_.component_meta = make_component_meta<Comp>();
        desc_.reset_defaults = [](void* comp) {
            if (!comp) return;
            *static_cast<Comp*>(comp) = Comp{};
        };
        desc_.attach_default_to_world = [](World& world, Entity e) -> void* {
            if (!world.is_alive(e)) return nullptr;
            return &world.add_component<Comp>(e, Comp{});
        };
        desc_.has_on_entity = [](const World& world, Entity e) -> bool {
            return world.has<Comp>(e);
        };
        desc_.remove_from_entity = [](World& world, Entity e) {
            world.remove_component<Comp>(e);
        };
        desc_.get_mut_on_entity = [](World& world, Entity e) -> void* {
            return world.get<Comp>(e);
        };
        desc_.get_const_on_entity = [](const World& world, Entity e) -> const void* {
            return world.get<Comp>(e);
        };
    }

    template <typename MemberT>
    ComponentBuilder& property(std::string name,
                               MemberT Comp::* member_ptr,
                               PropertyAttr attr = {}) {
        return property(std::move(name), member_ptr, detail::deduce_property_type<MemberT>(), std::move(attr));
    }

    template <typename MemberT>
    ComponentBuilder& property(std::string name,
                               MemberT Comp::* member_ptr,
                               PropertyType explicit_type,
                               PropertyAttr attr = {}) {
        PropertyMeta meta{};
        meta.name = std::move(name);
        meta.display_name = attr.display_name.empty() ? meta.name : std::move(attr.display_name);
        meta.category = attr.category.empty() ? desc_.category : std::move(attr.category);
        meta.tooltip = std::move(attr.tooltip);
        meta.type = explicit_type;
        const Comp sample{};
        meta.offset = static_cast<size_t>(
            reinterpret_cast<const char*>(&(sample.*member_ptr)) -
            reinterpret_cast<const char*>(&sample));
        meta.size = sizeof(MemberT);
        meta.read_only = attr.read_only;
        meta.serializable = attr.serializable;
        meta.inspectable = attr.inspectable;
        meta.replicated = attr.replicated;
        meta.has_range = attr.has_range;
        meta.min_val = attr.min_val;
        meta.max_val = attr.max_val;
        meta.step = attr.step;
        meta.enum_entries = std::move(attr.enum_entries);
        meta.asset_filter = std::move(attr.asset_filter);
        meta.has_default = true;
        meta.default_value = detail::read_member_value(sample.*member_ptr, explicit_type);
        if (explicit_type == PropertyType::Enum) {
            meta.default_value.string_val = std::string(meta.enum_name_for(meta.default_value.int_val));
        }

        meta.getter = [member_ptr, explicit_type](const void* comp) -> Result<PropertyValue> {
            if (!comp) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null component pointer"));
            }
            const auto* typed = static_cast<const Comp*>(comp);
            return detail::read_member_value(typed->*member_ptr, explicit_type);
        };
        meta.setter = [member_ptr](void* comp, const PropertyValue& value) -> Status {
            if (!comp) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null component pointer"));
            }
            auto* typed = static_cast<Comp*>(comp);
            return detail::write_member_value(typed->*member_ptr, value);
        };

        desc_.properties.push_back(std::move(meta));
        return *this;
    }

    ComponentBuilder& custom_property(std::string name,
                                      PropertyType type,
                                      size_t offset,
                                      size_t size,
                                      PropertyGetterFn getter,
                                      PropertySetterFn setter,
                                      PropertyAttr attr = {}) {
        PropertyMeta meta{};
        meta.name = std::move(name);
        meta.display_name = attr.display_name.empty() ? meta.name : std::move(attr.display_name);
        meta.category = attr.category.empty() ? desc_.category : std::move(attr.category);
        meta.tooltip = std::move(attr.tooltip);
        meta.type = type;
        meta.offset = offset;
        meta.size = size;
        meta.read_only = attr.read_only;
        meta.serializable = attr.serializable;
        meta.inspectable = attr.inspectable;
        meta.replicated = attr.replicated;
        meta.has_range = attr.has_range;
        meta.min_val = attr.min_val;
        meta.max_val = attr.max_val;
        meta.step = attr.step;
        meta.enum_entries = std::move(attr.enum_entries);
        meta.asset_filter = std::move(attr.asset_filter);
        meta.getter = std::move(getter);
        meta.setter = std::move(setter);
        if (meta.getter) {
            const Comp sample{};
            if (auto def = meta.getter(&sample)) {
                meta.has_default = true;
                meta.default_value = std::move(*def);
            }
        }
        desc_.properties.push_back(std::move(meta));
        return *this;
    }

    [[nodiscard]] ComponentTypeDesc build() {
        return std::move(desc_);
    }

private:
    ComponentTypeDesc desc_{};
};

// Thread-safe global reflection registry supporting built-in engine components
// and dynamic plugin component registration/unregistration (0 stale pointers).
class TypeRegistry {
public:
    [[nodiscard]] static TypeRegistry& instance();

    TypeRegistry(const TypeRegistry&) = delete;
    TypeRegistry& operator=(const TypeRegistry&) = delete;

    // Registers or updates a component descriptor. If `allow_overwrite` is false
    // and a component with the same name already exists, returns ValidationError.
    [[nodiscard]] Status register_type(ComponentTypeDesc desc, bool allow_overwrite = false);

    // Unregisters a component by canonical name (or short_name). Returns true if removed.
    bool unregister_type(std::string_view name);

    // Unregisters all plugin components registered under `plugin_name`. Returns count removed.
    size_t unregister_by_plugin(std::string_view plugin_name);

    [[nodiscard]] std::shared_ptr<const ComponentTypeDesc> find_by_name(std::string_view name) const;
    [[nodiscard]] std::shared_ptr<const ComponentTypeDesc> find_by_id(ComponentId id) const;

    template <typename Comp>
    [[nodiscard]] std::shared_ptr<const ComponentTypeDesc> find() const {
        return find_by_id(component_id<Comp>());
    }

    [[nodiscard]] bool has_type(std::string_view name) const;
    [[nodiscard]] size_t type_count() const;
    [[nodiscard]] std::vector<std::shared_ptr<const ComponentTypeDesc>> all_types() const;
    [[nodiscard]] std::vector<std::shared_ptr<const ComponentTypeDesc>> builtin_types() const;
    [[nodiscard]] std::vector<std::shared_ptr<const ComponentTypeDesc>> plugin_types() const;

private:
    friend void register_builtin_component_reflection();
    [[nodiscard]] static TypeRegistry& raw_instance();
    TypeRegistry() = default;

    // glibc's shared_mutex lets a steady stream of readers hold off a writer without limit, so new readers let a
    // waiting writer go first. Never take either lock while holding one: a reader would wait for itself.
    [[nodiscard]] std::shared_lock<std::shared_mutex> lock_for_read() const;
    [[nodiscard]] std::unique_lock<std::shared_mutex> lock_for_write();

    mutable std::shared_mutex mutex_;
    std::atomic<uint32_t> waiting_writers_{0u};
    std::unordered_map<std::string, std::shared_ptr<const ComponentTypeDesc>> by_name_;
    std::unordered_map<std::string, std::string> short_to_canonical_;
    std::unordered_map<ComponentId, std::string> id_to_canonical_;
    std::vector<std::string> insertion_order_;
};

// Idempotent, thread-safe registration of all 20 built-in core engine components
// (+ NameComponent = 21 total). Invoked automatically by TypeRegistry::instance().
void register_builtin_component_reflection();

} // namespace stratum::ecs
