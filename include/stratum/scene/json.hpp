#pragma once

#include "stratum/core/error.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stratum::scene {

struct JsonValue {
    enum class Type : uint8_t {
        Null = 0,
        Bool,
        Number,
        String,
        Array,
        Object
    };

    using Array = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;

    Type type = Type::Null;
    bool bool_val = false;
    double number_val = 0.0;
    std::string string_val;
    Array array_val;
    Object object_val;

    JsonValue() noexcept = default;
    JsonValue(std::nullptr_t) noexcept : type(Type::Null) {}
    JsonValue(bool b) noexcept : type(Type::Bool), bool_val(b) {}
    JsonValue(int i) noexcept : type(Type::Number), number_val(static_cast<double>(i)) {}
    JsonValue(int64_t i) noexcept : type(Type::Number), number_val(static_cast<double>(i)) {}
    JsonValue(uint32_t i) noexcept : type(Type::Number), number_val(static_cast<double>(i)) {}
    JsonValue(uint64_t i) noexcept : type(Type::Number), number_val(static_cast<double>(i)) {}
    JsonValue(float f) noexcept : type(Type::Number), number_val(static_cast<double>(f)) {}
    JsonValue(double d) noexcept : type(Type::Number), number_val(d) {}
    JsonValue(const char* s) : type(Type::String), string_val(s ? s : "") {}
    JsonValue(std::string_view s) : type(Type::String), string_val(s) {}
    JsonValue(std::string s) : type(Type::String), string_val(std::move(s)) {}
    JsonValue(Array arr) : type(Type::Array), array_val(std::move(arr)) {}
    JsonValue(Object obj) : type(Type::Object), object_val(std::move(obj)) {}

    [[nodiscard]] static JsonValue make_null() noexcept { return JsonValue(nullptr); }
    [[nodiscard]] static JsonValue make_array() noexcept {
        JsonValue v;
        v.type = Type::Array;
        return v;
    }
    [[nodiscard]] static JsonValue make_object() noexcept {
        JsonValue v;
        v.type = Type::Object;
        return v;
    }

    [[nodiscard]] bool is_null() const noexcept { return type == Type::Null; }
    [[nodiscard]] bool is_bool() const noexcept { return type == Type::Bool; }
    [[nodiscard]] bool is_number() const noexcept { return type == Type::Number; }
    [[nodiscard]] bool is_string() const noexcept { return type == Type::String; }
    [[nodiscard]] bool is_array() const noexcept { return type == Type::Array; }
    [[nodiscard]] bool is_object() const noexcept { return type == Type::Object; }

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept {
        if (type != Type::Object) {
            return nullptr;
        }
        for (const auto& [k, v] : object_val) {
            if (k == key) {
                return &v;
            }
        }
        return nullptr;
    }

    [[nodiscard]] JsonValue* find(std::string_view key) noexcept {
        if (type != Type::Object) {
            return nullptr;
        }
        for (auto& [k, v] : object_val) {
            if (k == key) {
                return &v;
            }
        }
        return nullptr;
    }

    void set(std::string_view key, JsonValue value) {
        if (type != Type::Object) {
            *this = make_object();
        }
        for (auto& [k, v] : object_val) {
            if (k == key) {
                v = std::move(value);
                return;
            }
        }
        object_val.emplace_back(std::string(key), std::move(value));
    }

    void push_back(JsonValue value) {
        if (type != Type::Array) {
            *this = make_array();
        }
        array_val.push_back(std::move(value));
    }

    [[nodiscard]] bool operator==(const JsonValue&) const = default;
};

[[nodiscard]] Result<JsonValue> parse_json(std::string_view text);
[[nodiscard]] std::string dump_json(const JsonValue& value, int indent = 2);

} // namespace stratum::scene
