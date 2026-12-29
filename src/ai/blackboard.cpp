#include "stratum/ai/blackboard.hpp"

#include "stratum/core/hash.hpp"

#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>

namespace stratum::ai {

namespace {

bool is_finite_f(float v) noexcept {
    return std::isfinite(v);
}

bool is_finite_v3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

uint64_t hash_u64(uint64_t seed, uint64_t v) noexcept {
    return hash_bytes(&v, sizeof(v), seed);
}

uint64_t hash_f32(uint64_t seed, float v) noexcept {
    const float norm = (v == 0.0f) ? 0.0f : v;
    uint32_t bits = 0u;
    std::memcpy(&bits, &norm, sizeof(bits));
    return hash_bytes(&bits, sizeof(bits), seed);
}

uint64_t hash_str(uint64_t seed, std::string_view sv) noexcept {
    uint64_t h = hash_u64(seed, static_cast<uint64_t>(sv.size()));
    if (!sv.empty()) {
        h = hash_bytes(sv.data(), sv.size(), h);
    }
    return h;
}

} // namespace

bool BlackboardValue::operator==(const BlackboardValue& other) const noexcept {
    if (data.index() != other.data.index()) {
        return false;
    }
    switch (type()) {
        case BlackboardValueType::None:
            return true;
        case BlackboardValueType::Bool:
            return std::get<bool>(data) == std::get<bool>(other.data);
        case BlackboardValueType::Int:
            return std::get<int32_t>(data) == std::get<int32_t>(other.data);
        case BlackboardValueType::Float:
            return std::get<float>(data) == std::get<float>(other.data);
        case BlackboardValueType::Vec3: {
            const Vec3 a = std::get<Vec3>(data);
            const Vec3 b = std::get<Vec3>(other.data);
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        case BlackboardValueType::Entity:
            return std::get<ecs::Entity>(data) == std::get<ecs::Entity>(other.data);
        case BlackboardValueType::String:
            return std::get<std::string>(data) == std::get<std::string>(other.data);
    }
    return false;
}

Blackboard::~Blackboard() {
    release_tracked_bytes();
}

Blackboard::Blackboard(const Blackboard& other)
    : entries_(other.entries_),
      change_counter_(other.change_counter_),
      tracked_bytes_(0u) {
    sync_tracked_bytes();
}

Blackboard& Blackboard::operator=(const Blackboard& other) {
    if (this != &other) {
        entries_ = other.entries_;
        change_counter_ = other.change_counter_;
        sync_tracked_bytes();
    }
    return *this;
}

Blackboard::Blackboard(Blackboard&& other) noexcept
    : entries_(std::move(other.entries_)),
      change_counter_(other.change_counter_),
      tracked_bytes_(other.tracked_bytes_) {
    other.change_counter_ = 0u;
    other.tracked_bytes_ = 0u;
}

Blackboard& Blackboard::operator=(Blackboard&& other) noexcept {
    if (this != &other) {
        release_tracked_bytes();
        entries_ = std::move(other.entries_);
        change_counter_ = other.change_counter_;
        tracked_bytes_ = other.tracked_bytes_;
        other.change_counter_ = 0u;
        other.tracked_bytes_ = 0u;
    }
    return *this;
}

void Blackboard::sync_tracked_bytes() noexcept {
    size_t total = 0u;
    for (const auto& [k, e] : entries_) {
        total += sizeof(std::pair<const std::string, Entry>) + k.capacity();
        if (const auto* s = std::get_if<std::string>(&e.value.data)) {
            total += s->capacity();
        }
    }
    if (total > tracked_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::AI, total - tracked_bytes_);
    } else if (tracked_bytes_ > total) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_ - total);
    }
    tracked_bytes_ = total;
}

void Blackboard::release_tracked_bytes() noexcept {
    if (tracked_bytes_ > 0u) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_);
        tracked_bytes_ = 0u;
    }
}

bool Blackboard::set(std::string_view key, const BlackboardValue& value) {
    if (key.empty() || value.is_none()) {
        return false;
    }
    if (const auto* fv = std::get_if<float>(&value.data)) {
        if (!is_finite_f(*fv)) return false;
    } else if (const auto* v3 = std::get_if<Vec3>(&value.data)) {
        if (!is_finite_v3(*v3)) return false;
    }

    auto it = entries_.find(key);
    if (it != entries_.end()) {
        if (it->second.value == value) {
            return true;
        }
        ++change_counter_;
        it->second.value = value;
        it->second.dirty = true;
        it->second.version = change_counter_;
    } else {
        ++change_counter_;
        entries_.emplace(std::string(key), Entry{value, true, change_counter_});
    }
    sync_tracked_bytes();
    return true;
}

bool Blackboard::set_bool(std::string_view key, bool value) {
    return set(key, BlackboardValue::make_bool(value));
}

bool Blackboard::set_int(std::string_view key, int32_t value) {
    return set(key, BlackboardValue::make_int(value));
}

bool Blackboard::set_float(std::string_view key, float value) {
    return set(key, BlackboardValue::make_float(value));
}

bool Blackboard::set_vec3(std::string_view key, Vec3 value) {
    return set(key, BlackboardValue::make_vec3(value));
}

bool Blackboard::set_entity(std::string_view key, ecs::Entity value) {
    return set(key, BlackboardValue::make_entity(value));
}

bool Blackboard::set_string(std::string_view key, std::string_view value) {
    return set(key, BlackboardValue::make_string(std::string(value)));
}

const BlackboardValue* Blackboard::find(std::string_view key) const noexcept {
    auto it = entries_.find(key);
    return (it != entries_.end()) ? &it->second.value : nullptr;
}

std::optional<bool> Blackboard::get_bool(std::string_view key) const noexcept {
    const BlackboardValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* p = std::get_if<bool>(&v->data)) return *p;
    return std::nullopt;
}

std::optional<int32_t> Blackboard::get_int(std::string_view key) const noexcept {
    const BlackboardValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* p = std::get_if<int32_t>(&v->data)) return *p;
    return std::nullopt;
}

std::optional<float> Blackboard::get_float(std::string_view key) const noexcept {
    const BlackboardValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* p = std::get_if<float>(&v->data)) return *p;
    if (const auto* pi = std::get_if<int32_t>(&v->data)) return static_cast<float>(*pi);
    return std::nullopt;
}

std::optional<Vec3> Blackboard::get_vec3(std::string_view key) const noexcept {
    const BlackboardValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* p = std::get_if<Vec3>(&v->data)) return *p;
    return std::nullopt;
}

std::optional<ecs::Entity> Blackboard::get_entity(std::string_view key) const noexcept {
    const BlackboardValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* p = std::get_if<ecs::Entity>(&v->data)) return *p;
    return std::nullopt;
}

std::optional<std::string_view> Blackboard::get_string(std::string_view key) const noexcept {
    const BlackboardValue* v = find(key);
    if (!v) return std::nullopt;
    if (const auto* p = std::get_if<std::string>(&v->data)) return std::string_view(*p);
    return std::nullopt;
}

bool Blackboard::has(std::string_view key) const noexcept {
    return entries_.find(key) != entries_.end();
}

BlackboardValueType Blackboard::type_of(std::string_view key) const noexcept {
    const BlackboardValue* v = find(key);
    return v ? v->type() : BlackboardValueType::None;
}

bool Blackboard::erase(std::string_view key) {
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        return false;
    }
    ++change_counter_;
    entries_.erase(it);
    sync_tracked_bytes();
    return true;
}

void Blackboard::clear() noexcept {
    entries_.clear();
    change_counter_ = 0u;
    release_tracked_bytes();
}

bool Blackboard::is_dirty(std::string_view key) const noexcept {
    auto it = entries_.find(key);
    return (it != entries_.end()) && it->second.dirty;
}

bool Blackboard::any_dirty() const noexcept {
    for (const auto& [k, e] : entries_) {
        (void)k;
        if (e.dirty) return true;
    }
    return false;
}

std::vector<std::string> Blackboard::dirty_keys() const {
    std::vector<std::string> out;
    for (const auto& [k, e] : entries_) {
        if (e.dirty) {
            out.push_back(k);
        }
    }
    return out;
}

void Blackboard::clear_dirty(std::string_view key) noexcept {
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        it->second.dirty = false;
    }
}

void Blackboard::clear_all_dirty() noexcept {
    for (auto& [k, e] : entries_) {
        (void)k;
        e.dirty = false;
    }
}

uint64_t Blackboard::compute_hash(const ecs::World* world) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, static_cast<uint64_t>(entries_.size()));
    for (const auto& [k, e] : entries_) {
        h = hash_str(h, k);
        h = hash_u64(h, static_cast<uint64_t>(e.value.type()));
        switch (e.value.type()) {
            case BlackboardValueType::None:
                break;
            case BlackboardValueType::Bool:
                h = hash_u64(h, std::get<bool>(e.value.data) ? 1u : 0u);
                break;
            case BlackboardValueType::Int:
                h = hash_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(std::get<int32_t>(e.value.data))));
                break;
            case BlackboardValueType::Float:
                h = hash_f32(h, std::get<float>(e.value.data));
                break;
            case BlackboardValueType::Vec3: {
                const Vec3 v = std::get<Vec3>(e.value.data);
                h = hash_f32(h, v.x);
                h = hash_f32(h, v.y);
                h = hash_f32(h, v.z);
                break;
            }
            case BlackboardValueType::Entity: {
                const ecs::Entity ent = std::get<ecs::Entity>(e.value.data);
                if (!ent.is_valid()) {
                    h = hash_u64(h, 0ULL);
                } else if (world != nullptr && world->is_alive(ent)) {
                    if (const auto* pid = world->get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                        h = hash_u64(h, 1ULL);
                        h = hash_u64(h, pid->hi);
                        h = hash_u64(h, pid->lo);
                    } else if (const auto* nc = world->get<ecs::NameComponent>(ent); nc && !nc->view().empty()) {
                        uint64_t dhi = 0ULL;
                        uint64_t dlo = 0ULL;
                        derive_dynamic_persistent_id(nc->view(), dhi, dlo);
                        h = hash_u64(h, 1ULL);
                        h = hash_u64(h, dhi);
                        h = hash_u64(h, dlo);
                    } else {
                        h = hash_u64(h, 3ULL);
                        h = hash_u64(h, ent.packed());
                    }
                } else {
                    h = hash_u64(h, 3ULL);
                    h = hash_u64(h, ent.packed());
                }
                break;
            }
            case BlackboardValueType::String:
                h = hash_str(h, std::get<std::string>(e.value.data));
                break;
        }
    }
    return (h == 0u) ? 1u : h;
}

scene::JsonValue Blackboard::to_json(const EntityToPersistentFn& to_id) const {
    scene::JsonValue arr = scene::JsonValue::make_array();
    for (const auto& [k, e] : entries_) {
        scene::JsonValue item = scene::JsonValue::make_object();
        item.set("key", k);
        item.set("type", std::string(blackboard_type_name(e.value.type())));
        item.set("dirty", e.dirty);
        switch (e.value.type()) {
            case BlackboardValueType::None:
                break;
            case BlackboardValueType::Bool:
                item.set("value", std::get<bool>(e.value.data));
                break;
            case BlackboardValueType::Int:
                item.set("value", static_cast<double>(std::get<int32_t>(e.value.data)));
                break;
            case BlackboardValueType::Float:
                item.set("value", static_cast<double>(std::get<float>(e.value.data)));
                break;
            case BlackboardValueType::Vec3: {
                const Vec3 v = std::get<Vec3>(e.value.data);
                scene::JsonValue a = scene::JsonValue::make_array();
                a.push_back(static_cast<double>(v.x));
                a.push_back(static_cast<double>(v.y));
                a.push_back(static_cast<double>(v.z));
                item.set("value", std::move(a));
                break;
            }
            case BlackboardValueType::Entity: {
                const ecs::Entity ent = std::get<ecs::Entity>(e.value.data);
                if (to_id && ent.is_valid()) {
                    const scene::EntityId pid = to_id(ent);
                    item.set("value", pid.is_valid() ? pid.to_string() : std::string());
                } else {
                    item.set("value", std::to_string(ent.packed()));
                }
                break;
            }
            case BlackboardValueType::String:
                item.set("value", std::get<std::string>(e.value.data));
                break;
        }
        arr.push_back(std::move(item));
    }
    return arr;
}

Status Blackboard::from_json(const scene::JsonValue& json, const PersistentToEntityFn& from_id) {
    if (!json.is_array()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Blackboard JSON must be an array"));
    }
    Blackboard next;
    for (const scene::JsonValue& item : json.array_val) {
        if (!item.is_object()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Blackboard entry must be object"));
        }
        const auto* kj = item.find("key");
        const auto* tj = item.find("type");
        const auto* vj = item.find("value");
        if (!kj || !kj->is_string() || kj->string_val.empty() || !tj || !tj->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Blackboard entry missing key or type"));
        }
        BlackboardValueType vt = BlackboardValueType::None;
        if (!parse_blackboard_type(tj->string_val, vt) || vt == BlackboardValueType::None) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid Blackboard entry type: " + tj->string_val));
        }
        bool ok = false;
        switch (vt) {
            case BlackboardValueType::Bool:
                if (vj && vj->is_bool()) ok = next.set_bool(kj->string_val, vj->bool_val);
                break;
            case BlackboardValueType::Int:
                if (vj && vj->is_number() && std::isfinite(vj->number_val) &&
                    std::floor(vj->number_val) == vj->number_val &&
                    vj->number_val >= static_cast<double>(std::numeric_limits<int32_t>::min()) &&
                    vj->number_val <= static_cast<double>(std::numeric_limits<int32_t>::max())) {
                    ok = next.set_int(kj->string_val, static_cast<int32_t>(vj->number_val));
                }
                break;
            case BlackboardValueType::Float:
                if (vj && vj->is_number() && std::isfinite(vj->number_val) &&
                    std::abs(vj->number_val) <= static_cast<double>(std::numeric_limits<float>::max())) {
                    ok = next.set_float(kj->string_val, static_cast<float>(vj->number_val));
                }
                break;
            case BlackboardValueType::Vec3:
                if (vj && vj->is_array() && vj->array_val.size() == 3u &&
                    vj->array_val[0].is_number() && vj->array_val[1].is_number() && vj->array_val[2].is_number()) {
                    const double dx = vj->array_val[0].number_val;
                    const double dy = vj->array_val[1].number_val;
                    const double dz = vj->array_val[2].number_val;
                    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
                    if (std::isfinite(dx) && std::isfinite(dy) && std::isfinite(dz) &&
                        std::abs(dx) <= max_f && std::abs(dy) <= max_f && std::abs(dz) <= max_f) {
                        ok = next.set_vec3(kj->string_val,
                                           Vec3(static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)));
                    }
                }
                break;
            case BlackboardValueType::Entity:
                if (vj && vj->is_string()) {
                    ecs::Entity ent = ecs::Entity::null();
                    bool parsed_ent = true;
                    if (!vj->string_val.empty()) {
                        if (from_id) {
                            if (auto pid = scene::EntityId::parse(vj->string_val)) {
                                ent = from_id(*pid);
                            } else {
                                parsed_ent = false;
                            }
                        } else {
                            uint64_t packed = 0u;
                            const char* beg = vj->string_val.data();
                            const char* end = beg + vj->string_val.size();
                            const auto [ptr, ec] = std::from_chars(beg, end, packed, 10);
                            if (ec == std::errc{} && ptr == end) {
                                ent = ecs::Entity{
                                    static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
                                    static_cast<uint32_t>(packed >> 32u)
                                };
                            } else {
                                parsed_ent = false;
                            }
                        }
                    }
                    if (parsed_ent) {
                        ok = next.set_entity(kj->string_val, ent);
                    }
                }
                break;
            case BlackboardValueType::String:
                if (vj && vj->is_string()) ok = next.set_string(kj->string_val, vj->string_val);
                break;
            case BlackboardValueType::None:
                break;
        }
        if (!ok) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid Blackboard value for key: " + kj->string_val));
        }
        if (const auto* dj = item.find("dirty"); dj && dj->is_bool() && !dj->bool_val) {
            next.clear_dirty(kj->string_val);
        }
    }
    *this = std::move(next);
    return {};
}

void Blackboard::to_save_entries(std::vector<scene::SaveBlackboardEntry>& out,
                                 const EntityToPersistentFn& to_id) const {
    out.clear();
    out.reserve(entries_.size());
    for (const auto& [k, e] : entries_) {
        scene::SaveBlackboardEntry se{};
        se.key = k;
        se.value_type = static_cast<uint8_t>(e.value.type());
        se.dirty = e.dirty;
        switch (e.value.type()) {
            case BlackboardValueType::None:
                break;
            case BlackboardValueType::Bool:
                se.bool_val = std::get<bool>(e.value.data);
                break;
            case BlackboardValueType::Int:
                se.int_val = std::get<int32_t>(e.value.data);
                break;
            case BlackboardValueType::Float:
                se.float_val = std::get<float>(e.value.data);
                break;
            case BlackboardValueType::Vec3:
                se.vec3_val = std::get<Vec3>(e.value.data).to_float3();
                break;
            case BlackboardValueType::Entity: {
                const ecs::Entity ent = std::get<ecs::Entity>(e.value.data);
                if (to_id && ent.is_valid()) {
                    se.entity_val = to_id(ent);
                }
                break;
            }
            case BlackboardValueType::String:
                se.string_val = std::get<std::string>(e.value.data);
                break;
        }
        out.push_back(std::move(se));
    }
}

void Blackboard::from_save_entries(const std::vector<scene::SaveBlackboardEntry>& saved,
                                   const PersistentToEntityFn& from_id) {
    clear();
    for (const scene::SaveBlackboardEntry& se : saved) {
        if (se.key.empty()) continue;
        bool ok = false;
        switch (static_cast<BlackboardValueType>(se.value_type)) {
            case BlackboardValueType::Bool:
                ok = set_bool(se.key, se.bool_val);
                break;
            case BlackboardValueType::Int:
                ok = set_int(se.key, se.int_val);
                break;
            case BlackboardValueType::Float:
                ok = set_float(se.key, se.float_val);
                break;
            case BlackboardValueType::Vec3:
                ok = set_vec3(se.key, Vec3(se.vec3_val));
                break;
            case BlackboardValueType::Entity: {
                ecs::Entity ent = ecs::Entity::null();
                if (se.entity_val.is_valid() && from_id) {
                    ent = from_id(se.entity_val);
                }
                ok = set_entity(se.key, ent);
                break;
            }
            case BlackboardValueType::String:
                ok = set_string(se.key, se.string_val);
                break;
            case BlackboardValueType::None:
                break;
        }
        if (ok && !se.dirty) {
            clear_dirty(se.key);
        }
    }
}

bool Blackboard::operator==(const Blackboard& other) const noexcept {
    if (entries_.size() != other.entries_.size()) return false;
    auto it_a = entries_.begin();
    auto it_b = other.entries_.begin();
    while (it_a != entries_.end()) {
        if (it_a->first != it_b->first || !(it_a->second.value == it_b->second.value)) {
            return false;
        }
        ++it_a;
        ++it_b;
    }
    return true;
}

std::string_view blackboard_type_name(BlackboardValueType type) noexcept {
    switch (type) {
        case BlackboardValueType::None:   return "None";
        case BlackboardValueType::Bool:   return "Bool";
        case BlackboardValueType::Int:    return "Int";
        case BlackboardValueType::Float:  return "Float";
        case BlackboardValueType::Vec3:   return "Vec3";
        case BlackboardValueType::Entity: return "Entity";
        case BlackboardValueType::String: return "String";
    }
    return "None";
}

bool parse_blackboard_type(std::string_view sv, BlackboardValueType& out) noexcept {
    if (sv == "None")   { out = BlackboardValueType::None;   return true; }
    if (sv == "Bool")   { out = BlackboardValueType::Bool;   return true; }
    if (sv == "Int")    { out = BlackboardValueType::Int;    return true; }
    if (sv == "Float")  { out = BlackboardValueType::Float;  return true; }
    if (sv == "Vec3")   { out = BlackboardValueType::Vec3;   return true; }
    if (sv == "Entity") { out = BlackboardValueType::Entity; return true; }
    if (sv == "String") { out = BlackboardValueType::String; return true; }
    return false;
}

} // namespace stratum::ai
