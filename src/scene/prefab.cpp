#include "stratum/scene/prefab.hpp"
#include "stratum/core/os.hpp"

#include "stratum/core/math.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::scene {

namespace {

bool is_virtual_uri(std::string_view uri) noexcept {
    return uri.empty() ||
           uri.starts_with("proc://") ||
           uri.starts_with("tex://") ||
           uri.starts_with("audio://") ||
           uri.starts_with("asset://") ||
           uri.starts_with("file://") ||
           uri.starts_with("data:");
}

std::filesystem::path canonical_or_abs(const std::filesystem::path& p) {
    std::error_code ec;
    const std::filesystem::path c = std::filesystem::weakly_canonical(p, ec);
    if (!ec) return c;
    const std::filesystem::path a = std::filesystem::absolute(p, ec);
    if (!ec) return a.lexically_normal();
    return p.lexically_normal();
}

std::string rebase_relative_uri(const std::string& uri,
                                const std::filesystem::path& from_dir,
                                const std::filesystem::path& to_dir) {
    if (is_virtual_uri(uri) || from_dir.empty()) {
        return uri;
    }
    const std::filesystem::path p(uri);
    if (p.is_absolute()) {
        return uri;
    }
    const std::filesystem::path abs_from = canonical_or_abs(from_dir / p);
    if (to_dir.empty()) {
        return abs_from.generic_string();
    }
    const std::filesystem::path abs_to = canonical_or_abs(to_dir);
    if (abs_from == abs_to) {
        return uri;
    }
    std::error_code ec;
    const std::filesystem::path rel = std::filesystem::relative(abs_from, abs_to, ec);
    if (!ec && !rel.empty()) {
        return rel.generic_string();
    }
    return abs_from.generic_string();
}

void rebase_entity_uris(SceneEntity& e,
                        const std::filesystem::path& from_dir,
                        const std::filesystem::path& to_dir) {
    if (from_dir.empty()) return;
    if (!e.mesh.empty()) {
        e.mesh = rebase_relative_uri(e.mesh, from_dir, to_dir);
    }
    if (!e.material_graph_uri.empty()) {
        e.material_graph_uri = rebase_relative_uri(e.material_graph_uri, from_dir, to_dir);
    }
    if (e.material) {
        e.material->albedo_tex = rebase_relative_uri(e.material->albedo_tex, from_dir, to_dir);
        e.material->normal_tex = rebase_relative_uri(e.material->normal_tex, from_dir, to_dir);
        e.material->orm_tex = rebase_relative_uri(e.material->orm_tex, from_dir, to_dir);
        e.material->emissive_tex = rebase_relative_uri(e.material->emissive_tex, from_dir, to_dir);
    }
    if (e.skeleton) {
        e.skeleton->uri = rebase_relative_uri(e.skeleton->uri, from_dir, to_dir);
        e.skeleton->anim_graph_uri = rebase_relative_uri(e.skeleton->anim_graph_uri, from_dir, to_dir);
    }
    if (e.audio) {
        e.audio->uri = rebase_relative_uri(e.audio->uri, from_dir, to_dir);
    }
    if (e.script) {
        e.script->uri = rebase_relative_uri(e.script->uri, from_dir, to_dir);
    }
    if (e.ai_agent && !e.ai_agent->behavior_tree_uri.empty()) {
        e.ai_agent->behavior_tree_uri = rebase_relative_uri(e.ai_agent->behavior_tree_uri, from_dir, to_dir);
    }
    if (e.particle_emitter) {
        if (!e.particle_emitter->texture_uri.empty()) {
            e.particle_emitter->texture_uri = rebase_relative_uri(e.particle_emitter->texture_uri, from_dir, to_dir);
        }
        if (!e.particle_emitter->vfx_uri.empty()) {
            e.particle_emitter->vfx_uri = rebase_relative_uri(e.particle_emitter->vfx_uri, from_dir, to_dir);
        }
    }
    if (e.terrain) {
        if (!e.terrain->heightmap_uri.empty()) {
            e.terrain->heightmap_uri = rebase_relative_uri(e.terrain->heightmap_uri, from_dir, to_dir);
        }
        for (std::string& luri : e.terrain->layer_albedo_uri) {
            if (!luri.empty()) luri = rebase_relative_uri(luri, from_dir, to_dir);
        }
    }
    if (e.foliage) {
        if (!e.foliage->foliage_uri.empty()) {
            e.foliage->foliage_uri = rebase_relative_uri(e.foliage->foliage_uri, from_dir, to_dir);
        }
        for (SceneFoliageLayer& fl : e.foliage->layers) {
            if (!fl.mesh.empty()) fl.mesh = rebase_relative_uri(fl.mesh, from_dir, to_dir);
            if (!fl.albedo_tex.empty()) fl.albedo_tex = rebase_relative_uri(fl.albedo_tex, from_dir, to_dir);
        }
    }
}

Result<std::filesystem::path> resolve_prefab_uri_path(std::string_view uri,
                                                      const std::filesystem::path& base_dir,
                                                      const assets::AssetDatabase* db) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Empty prefab URI"));
    }
    if (uri.starts_with("asset://")) {
        if (db) {
            if (auto resolved = db->resolve_uri(uri, base_dir)) {
                return canonical_or_abs(*resolved);
            }
        }
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Unable to resolve asset:// prefab URI: " + std::string(uri)));
    }
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    std::error_code ec;
    if (!std::filesystem::exists(p, ec) || ec || !std::filesystem::is_regular_file(p, ec) || ec) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Prefab file not found: " + p.string()));
    }
    return canonical_or_abs(p);
}

Quat euler_xyz_deg_to_quat(Float3 deg) noexcept {
    const Quat qx = Quat::from_axis_angle(Vec3::unit_x(), radians(deg.x));
    const Quat qy = Quat::from_axis_angle(Vec3::unit_y(), radians(deg.y));
    const Quat qz = Quat::from_axis_angle(Vec3::unit_z(), radians(deg.z));
    return (qz * qy * qx).normalized();
}

Float3 quat_to_euler_xyz_deg(Quat q) noexcept {
    q = q.normalized();
    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;
    const float sin_y = std::clamp(2.0f * (q.w * q.y - q.x * q.z), -1.0f, 1.0f);
    const float ry = std::asin(sin_y);
    float rx = 0.0f;
    float rz = 0.0f;
    if (std::abs(std::cos(ry)) > 1e-4f) {
        rx = std::atan2(2.0f * (q.y * q.z + q.w * q.x), 1.0f - 2.0f * (xx + yy));
        rz = std::atan2(2.0f * (q.x * q.y + q.w * q.z), 1.0f - 2.0f * (yy + zz));
    } else {
        rx = std::atan2(-2.0f * (q.y * q.z - q.w * q.x), 1.0f - 2.0f * (xx + zz));
        rz = 0.0f;
    }
    return Float3{degrees(rx), degrees(ry), degrees(rz)};
}

void compose_instance_transform_on_root(SceneEntity& root,
                                        Float3 inst_pos,
                                        Float3 inst_rot,
                                        Float3 inst_scale) noexcept {
    const bool local_is_identity =
        root.pos == Float3{0.0f, 0.0f, 0.0f} &&
        root.rot == Float3{0.0f, 0.0f, 0.0f} &&
        root.scale == Float3{1.0f, 1.0f, 1.0f};
    if (local_is_identity) {
        root.pos = inst_pos;
        root.rot = inst_rot;
        root.scale = inst_scale;
        return;
    }

    const Quat qi = euler_xyz_deg_to_quat(inst_rot);
    const Quat ql = euler_xyz_deg_to_quat(root.rot);
    const Vec3 scaled_local(root.pos.x * inst_scale.x,
                            root.pos.y * inst_scale.y,
                            root.pos.z * inst_scale.z);
    root.pos = (Vec3(inst_pos) + qi.rotate(scaled_local)).to_float3();
    if (inst_rot == Float3{0.0f, 0.0f, 0.0f}) {
        // Keep exact local Euler degrees if instance has zero rotation
    } else if (root.rot == Float3{0.0f, 0.0f, 0.0f}) {
        root.rot = inst_rot;
    } else {
        root.rot = quat_to_euler_xyz_deg(qi * ql);
    }
    root.scale = Float3{
        inst_scale.x * root.scale.x,
        inst_scale.y * root.scale.y,
        inst_scale.z * root.scale.z
    };
}

Result<float> json_val_to_f1(const JsonValue& v, std::string_view field) {
    if (!v.is_number()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Override '" + std::string(field) + "' expects a number"));
    }
    const float f = static_cast<float>(v.number_val);
    if (!std::isfinite(f)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Override '" + std::string(field) + "' must be finite"));
    }
    return f;
}

Result<Float3> json_val_to_f3(const JsonValue& v, std::string_view field) {
    if (!v.is_array() || v.array_val.size() != 3) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Override '" + std::string(field) + "' expects [x, y, z]"));
    }
    Float3 out{};
    for (size_t i = 0; i < 3; ++i) {
        auto f = json_val_to_f1(v.array_val[i], field);
        if (!f) return std::unexpected(f.error());
        if (i == 0) out.x = *f;
        else if (i == 1) out.y = *f;
        else out.z = *f;
    }
    return out;
}

Result<Float4> json_val_to_f4(const JsonValue& v, std::string_view field) {
    if (!v.is_array() || (v.array_val.size() != 3 && v.array_val.size() != 4)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Override '" + std::string(field) + "' expects [r, g, b] or [r, g, b, a]"));
    }
    Float4 out{1.0f, 1.0f, 1.0f, 1.0f};
    for (size_t i = 0; i < v.array_val.size(); ++i) {
        auto f = json_val_to_f1(v.array_val[i], field);
        if (!f) return std::unexpected(f.error());
        if (i == 0) out.x = *f;
        else if (i == 1) out.y = *f;
        else if (i == 2) out.z = *f;
        else out.w = *f;
    }
    return out;
}

Result<ecs::BodyType> parse_body_type(std::string_view s) {
    if (s == "static") return ecs::BodyType::Static;
    if (s == "dynamic") return ecs::BodyType::Dynamic;
    if (s == "kinematic") return ecs::BodyType::Kinematic;
    return std::unexpected(make_error(ErrorCode::ValidationError,
                                      "Invalid physics body type override: " + std::string(s)));
}

Result<ecs::ShapeType> parse_shape_type(std::string_view s) {
    if (s == "sphere") return ecs::ShapeType::Sphere;
    if (s == "box") return ecs::ShapeType::Box;
    if (s == "capsule") return ecs::ShapeType::Capsule;
    if (s == "plane") return ecs::ShapeType::Plane;
    return std::unexpected(make_error(ErrorCode::ValidationError,
                                      "Invalid physics shape type override: " + std::string(s)));
}

void rename_flattened_entry_path(std::vector<FlattenedPrefabEntity>& entries,
                                 FlattenedPrefabEntity& tgt,
                                 const std::string& new_leaf_name) {
    const std::string old_path = tgt.local_path;
    const size_t slash = old_path.rfind('/');
    const std::string new_path = (slash == std::string::npos)
        ? new_leaf_name
        : (old_path.substr(0, slash + 1) + new_leaf_name);
    if (new_path == old_path) {
        return;
    }
    const std::string old_prefix = old_path + "/";
    const std::string new_prefix = new_path + "/";
    tgt.local_path = new_path;
    for (FlattenedPrefabEntity& fe : entries) {
        if (&fe == &tgt) continue;
        if (fe.local_parent == old_path) {
            fe.local_parent = new_path;
            fe.entity.parent = new_path;
        } else if (fe.local_parent.starts_with(old_prefix)) {
            fe.local_parent = new_prefix + fe.local_parent.substr(old_prefix.size());
            fe.entity.parent = fe.local_parent;
        }
        if (fe.local_path.starts_with(old_prefix)) {
            fe.local_path = new_prefix + fe.local_path.substr(old_prefix.size());
        }
    }
}

FlattenedPrefabEntity* find_override_target(std::vector<FlattenedPrefabEntity>& entries,
                                            const PrefabOverride& ov) noexcept {
    // 1. Match by persistent target_local_id FIRST (survives renames/reparents inside prefab!)
    if (ov.target_local_id.is_valid()) {
        for (FlattenedPrefabEntity& fe : entries) {
            if (fe.local_id == ov.target_local_id) {
                return &fe;
            }
        }
    }
    // 2. Fallback: empty target_path targets primary root entity
    if (ov.target_path.empty()) {
        for (FlattenedPrefabEntity& fe : entries) {
            if (fe.local_parent.empty()) {
                return &fe;
            }
        }
        return entries.empty() ? nullptr : &entries[0];
    }
    // 3. Match exact local_path
    for (FlattenedPrefabEntity& fe : entries) {
        if (fe.local_path == ov.target_path) {
            return &fe;
        }
    }
    // 4. Match simple entity name
    for (FlattenedPrefabEntity& fe : entries) {
        if (fe.entity.name == ov.target_path) {
            return &fe;
        }
    }
    return nullptr;
}

Result<std::vector<FlattenedPrefabEntity>> flatten_prefab_recursive(
    const std::filesystem::path& prefab_path,
    const std::filesystem::path& target_base_dir,
    const assets::AssetDatabase* db,
    uint32_t depth,
    std::vector<std::string>& active_stack,
    std::unordered_set<std::string>& seen_prefab_files,
    std::vector<std::filesystem::path>* out_prefab_files) {
    if (depth > kMaxPrefabDepth) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Prefab nesting depth exceeds maximum ({}) at '{}'",
                        kMaxPrefabDepth, prefab_path.string())));
    }

    const std::filesystem::path canon = canonical_or_abs(prefab_path);
    const std::string canon_key = canon.generic_string();
    if (std::find(active_stack.begin(), active_stack.end(), canon_key) != active_stack.end()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Prefab cycle detected involving: " + canon_key));
    }

    if (seen_prefab_files.insert(canon_key).second && out_prefab_files) {
        out_prefab_files->push_back(canon);
    }

    auto loaded = load_stprefab(canon);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    PrefabDocument prefab = std::move(*loaded);
    if (auto vst = validate_prefab(prefab); !vst) {
        return std::unexpected(vst.error());
    }
    ensure_prefab_entity_ids(prefab);

    active_stack.push_back(canon_key);
    struct StackPopGuard {
        std::vector<std::string>& s;
        ~StackPopGuard() { s.pop_back(); }
    } pop_guard{active_stack};

    const std::filesystem::path prefab_dir = canon.parent_path();
    std::vector<FlattenedPrefabEntity> entries;

    // 1. Inherit from `base:` prefab if this is a prefab variant
    if (!prefab.base_uri.empty()) {
        auto base_path = resolve_prefab_uri_path(prefab.base_uri, prefab_dir, db);
        if (!base_path) {
            return std::unexpected(base_path.error());
        }
        auto base_entries = flatten_prefab_recursive(
            *base_path, target_base_dir, db, depth + 1, active_stack, seen_prefab_files, out_prefab_files);
        if (!base_entries) {
            return std::unexpected(base_entries.error());
        }
        entries = std::move(*base_entries);

        // Apply variant base_overrides onto inherited entities
        for (const PrefabOverride& ov : prefab.base_overrides) {
            FlattenedPrefabEntity* tgt = find_override_target(entries, ov);
            if (!tgt) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Prefab variant '" + prefab.name + "' override target not found: " +
                    (ov.target_path.empty() ? ov.target_local_id.to_string() : ov.target_path)));
            }
            if (auto st = apply_prefab_override(tgt->entity, ov, prefab_dir, target_base_dir); !st) {
                return std::unexpected(st.error());
            }
            if (!ov.remove_component && ov.field_path == "name") {
                rename_flattened_entry_path(entries, *tgt, tgt->entity.name);
            }
        }
    }

    // 2. Merge or append this prefab's own entities (overlay matching inherited entity or add new child/root)
    for (SceneEntity se : prefab.entities) {
        rebase_entity_uris(se, prefab_dir, target_base_dir);

        FlattenedPrefabEntity* existing = nullptr;
        if (!prefab.base_uri.empty()) {
            for (FlattenedPrefabEntity& fe : entries) {
                if ((se.id.is_valid() && fe.local_id == se.id) || fe.local_path == se.name) {
                    existing = &fe;
                    break;
                }
            }
        }
        if (existing) {
            const EntityId preserved_id = existing->local_id;
            const std::string preserved_path = existing->local_path;
            existing->entity = std::move(se);
            existing->entity.id = preserved_id;
            existing->local_id = preserved_id;
            existing->local_path = preserved_path;
            existing->local_parent = existing->entity.parent;
        } else {
            FlattenedPrefabEntity fe{};
            fe.local_id = se.id;
            fe.local_path = se.name;
            fe.local_parent = se.parent;
            fe.entity = std::move(se);
            entries.push_back(std::move(fe));
        }
    }

    // 3. Expand nested `prefab_instance` declarations inside this prefab
    for (const ScenePrefabInstance& ni : prefab.prefab_instances) {
        auto nested_path = resolve_prefab_uri_path(ni.prefab_uri, prefab_dir, db);
        if (!nested_path) {
            return std::unexpected(nested_path.error());
        }
        auto nested_res = flatten_prefab_recursive(
            *nested_path, target_base_dir, db, depth + 1, active_stack, seen_prefab_files, out_prefab_files);
        if (!nested_res) {
            return std::unexpected(nested_res.error());
        }
        std::vector<FlattenedPrefabEntity> nested = std::move(*nested_res);

        // Count nested roots to decide clean path naming
        size_t nested_root_count = 0;
        for (const FlattenedPrefabEntity& nfe : nested) {
            if (nfe.local_parent.empty()) ++nested_root_count;
        }

        // Compose nested instance transform onto nested root(s), then apply ni.overrides
        for (FlattenedPrefabEntity& nfe : nested) {
            if (nfe.local_parent.empty()) {
                compose_instance_transform_on_root(nfe.entity, ni.pos, ni.rot, ni.scale);
            }
        }
        for (const PrefabOverride& ov : ni.overrides) {
            FlattenedPrefabEntity* tgt = find_override_target(nested, ov);
            if (!tgt) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Nested prefab_instance '" + ni.name + "' override target not found: " +
                    (ov.target_path.empty() ? ov.target_local_id.to_string() : ov.target_path)));
            }
            if (auto st = apply_prefab_override(tgt->entity, ov, prefab_dir, target_base_dir); !st) {
                return std::unexpected(st.error());
            }
            if (!ov.remove_component && ov.field_path == "name") {
                rename_flattened_entry_path(nested, *tgt, tgt->entity.name);
            }
        }

        // Build local path remapping table for nested entries
        std::unordered_map<std::string, std::string> nested_path_map;
        nested_path_map.reserve(nested.size());
        for (const FlattenedPrefabEntity& nfe : nested) {
            const std::string mapped = (nested_root_count == 1 && nfe.local_parent.empty())
                ? ni.name
                : (ni.name + "/" + nfe.local_path);
            nested_path_map.emplace(nfe.local_path, mapped);
        }

        for (FlattenedPrefabEntity& nfe : nested) {
            const std::string new_path = nested_path_map.at(nfe.local_path);
            const std::string new_parent = nfe.local_parent.empty()
                ? ni.parent
                : nested_path_map.at(nfe.local_parent);
            const EntityId derived_local_id = EntityId::derive(ni.instance_id, nfe.local_id);

            FlattenedPrefabEntity out_fe{};
            out_fe.local_id = derived_local_id;
            out_fe.local_path = new_path;
            out_fe.local_parent = new_parent;
            out_fe.entity = std::move(nfe.entity);
            out_fe.entity.id = derived_local_id;
            out_fe.entity.name = new_path;
            out_fe.entity.parent = new_parent;
            entries.push_back(std::move(out_fe));
        }
    }

    // 4. Validate local uniqueness & parent references inside flattened prefab
    std::unordered_set<std::string> local_paths;
    std::unordered_set<EntityId> local_ids;
    local_paths.reserve(entries.size());
    local_ids.reserve(entries.size());
    for (const FlattenedPrefabEntity& fe : entries) {
        if (!local_paths.insert(fe.local_path).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Duplicate entity path '" + fe.local_path + "' in prefab '" + prefab.name + "'"));
        }
        if (fe.local_id.is_valid() && !local_ids.insert(fe.local_id).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Duplicate local EntityId in prefab '" + prefab.name + "'"));
        }
    }
    for (const FlattenedPrefabEntity& fe : entries) {
        if (!fe.local_parent.empty() && !local_paths.contains(fe.local_parent)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Prefab '" + prefab.name + "' entity '" + fe.local_path +
                "' references missing parent '" + fe.local_parent + "'"));
        }
    }

    return entries;
}

} // namespace

Result<PrefabDocument> load_stprefab(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open prefab file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    auto doc = parse_stprefab(oss.str());
    if (!doc) {
        return std::unexpected(doc.error());
    }
    if (auto mst = migrate_prefab_document(*doc); !mst) {
        return std::unexpected(mst.error());
    }
    return doc;
}

Status save_stprefab(const std::filesystem::path& path, const PrefabDocument& doc) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_stprefab"));
    }
    const std::string text = format_stprefab(doc);
    return core::os_write_file_atomic_durable(path, text, "tmp");
}

JsonValue prefab_to_json(const PrefabDocument& doc) {
    JsonValue root = JsonValue::make_object();
    root.set("version", doc.schema_version);
    root.set("name", doc.name);
    if (!doc.base_uri.empty()) {
        root.set("base", doc.base_uri);
    }
    if (!doc.base_overrides.empty()) {
        JsonValue ovs = JsonValue::make_array();
        for (const PrefabOverride& ov : doc.base_overrides) {
            ovs.push_back(prefab_override_to_json(ov));
        }
        root.set("base_overrides", std::move(ovs));
    }
    JsonValue ents = JsonValue::make_array();
    for (const SceneEntity& e : doc.entities) {
        ents.push_back(entity_to_json(e));
    }
    root.set("entities", std::move(ents));
    if (!doc.prefab_instances.empty()) {
        JsonValue pis = JsonValue::make_array();
        for (const ScenePrefabInstance& pi : doc.prefab_instances) {
            pis.push_back(prefab_instance_to_json(pi));
        }
        root.set("prefab_instances", std::move(pis));
    }
    return root;
}

Result<PrefabDocument> prefab_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Prefab JSON root must be an object"));
    }
    PrefabDocument doc;
    doc.schema_version = 1u;
    if (const auto* ver = json.find("version")) {
        if (!ver->is_number()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Prefab JSON 'version' must be a number"));
        }
        const double rounded = std::round(ver->number_val);
        if (ver->number_val < 0.0 || std::abs(ver->number_val - rounded) > 1e-6) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Prefab JSON 'version' must be an integer"));
        }
        const uint32_t v = static_cast<uint32_t>(rounded);
        if (v == 0u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Prefab JSON 'version' cannot be 0"));
        }
        if (v > kCurrentSceneSchemaVersion) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                std::format("Unsupported prefab schema version {} (engine supports up to {})",
                            v, kCurrentSceneSchemaVersion)));
        }
        doc.schema_version = v;
    }
    if (const auto* n = json.find("name"); n && n->is_string()) {
        doc.name = n->string_val;
    }
    if (const auto* b = json.find("base"); b && b->is_string()) {
        doc.base_uri = b->string_val;
    }
    if (const auto* ovs = json.find("base_overrides"); ovs && ovs->is_array()) {
        for (const JsonValue& ovj : ovs->array_val) {
            auto ov = prefab_override_from_json(ovj);
            if (!ov) return std::unexpected(ov.error());
            doc.base_overrides.push_back(std::move(*ov));
        }
    }
    if (const auto* ents = json.find("entities"); ents && ents->is_array()) {
        for (const JsonValue& ej : ents->array_val) {
            auto e = entity_from_json(ej);
            if (!e) return std::unexpected(e.error());
            doc.entities.push_back(std::move(*e));
        }
    }
    if (const auto* pis = json.find("prefab_instances"); pis && pis->is_array()) {
        for (const JsonValue& pij : pis->array_val) {
            auto pi = prefab_instance_from_json(pij);
            if (!pi) return std::unexpected(pi.error());
            doc.prefab_instances.push_back(std::move(*pi));
        }
    }
    return doc;
}

void ensure_prefab_entity_ids(PrefabDocument& doc) {
    std::unordered_set<EntityId> used;
    used.reserve(doc.entities.size() + doc.prefab_instances.size());
    for (const SceneEntity& e : doc.entities) {
        if (e.id.is_valid()) used.insert(e.id);
    }
    for (const ScenePrefabInstance& pi : doc.prefab_instances) {
        if (pi.instance_id.is_valid()) used.insert(pi.instance_id);
    }

    const std::string ent_domain = "stratum.prefab.entity:" + doc.name;
    for (size_t i = 0; i < doc.entities.size(); ++i) {
        SceneEntity& e = doc.entities[i];
        if (!e.id.is_valid()) {
            const std::string key = e.name.empty() ? std::format("__entity_{}", i) : e.name;
            EntityId cand = EntityId::from_path(ent_domain, key);
            uint32_t salt = 1;
            while (!used.insert(cand).second) {
                cand = EntityId::from_path(ent_domain, std::format("{}#{}", key, salt++));
            }
            e.id = cand;
        }
    }

    const std::string inst_domain = "stratum.prefab.inst:" + doc.name;
    for (size_t i = 0; i < doc.prefab_instances.size(); ++i) {
        ScenePrefabInstance& pi = doc.prefab_instances[i];
        if (!pi.instance_id.is_valid()) {
            const std::string key = pi.name.empty()
                ? std::format("__nested_{}", i)
                : pi.name;
            EntityId cand = EntityId::from_path(inst_domain, key);
            uint32_t salt = 1;
            while (!used.insert(cand).second) {
                cand = EntityId::from_path(inst_domain, std::format("{}#{}", key, salt++));
            }
            pi.instance_id = cand;
        }
    }
}

Result<MigrationReport> migrate_prefab_document(PrefabDocument& doc) {
    if (doc.schema_version == 0u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Prefab schema_version cannot be 0"));
    }
    if (doc.schema_version > kCurrentSceneSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported prefab schema version {} (engine supports up to {})",
                        doc.schema_version, kCurrentSceneSchemaVersion)));
    }
    MigrationReport report{};
    report.from_version = doc.schema_version;
    report.to_version = doc.schema_version;

    while (doc.schema_version < kCurrentSceneSchemaVersion) {
        if (doc.schema_version == 1u) {
            uint32_t missing_ents = 0;
            uint32_t missing_insts = 0;
            for (const SceneEntity& e : doc.entities) {
                if (!e.id.is_valid()) ++missing_ents;
            }
            for (const ScenePrefabInstance& pi : doc.prefab_instances) {
                if (!pi.instance_id.is_valid()) ++missing_insts;
            }
            ensure_prefab_entity_ids(doc);
            report.assigned_entity_ids += missing_ents;
            report.assigned_instance_ids += missing_insts;
            doc.schema_version = 2u;
            report.to_version = 2u;
            report.migrated = true;
        }
    }
    return report;
}

Status validate_prefab(const PrefabDocument& doc) {
    if (doc.schema_version == 0u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Prefab schema_version cannot be 0"));
    }
    if (doc.schema_version > kCurrentSceneSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported prefab schema version {} (engine supports up to {})",
                        doc.schema_version, kCurrentSceneSchemaVersion)));
    }
    if (doc.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Prefab name cannot be empty"));
    }
    if (!doc.base_uri.empty()) {
        if (doc.base_uri.starts_with("asset://")) {
            if (auto u = assets::AssetUuid::parse(doc.base_uri); !u) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid asset:// base prefab URI: " + doc.base_uri));
            }
        } else if (const size_t scheme = doc.base_uri.find("://"); scheme != std::string::npos) {
            if (doc.base_uri.substr(0, scheme) != "file" || doc.base_uri.size() <= scheme + 3) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Unsupported base prefab URI scheme: " + doc.base_uri));
            }
        }
    }
    for (const PrefabOverride& ov : doc.base_overrides) {
        if (ov.field_path.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Prefab base_override field_path cannot be empty in " + doc.name));
        }
    }

    // Reuse SceneDocument validator for all entities & nested prefab_instances.
    // For variant prefabs (`!base_uri.empty()`), entity/instance parent names may refer to
    // entities inherited from `base_uri`, so clear external parent refs during standalone check
    // (full parent validation runs after inheritance flattening).
    SceneDocument proxy{};
    proxy.schema_version = doc.schema_version;
    proxy.name = doc.name;
    proxy.entities = doc.entities;
    proxy.prefab_instances = doc.prefab_instances;
    if (!doc.base_uri.empty()) {
        std::unordered_set<std::string> local_names;
        for (const SceneEntity& e : proxy.entities) local_names.insert(e.name);
        for (const ScenePrefabInstance& pi : proxy.prefab_instances) local_names.insert(pi.name);
        for (SceneEntity& e : proxy.entities) {
            if (!e.parent.empty() && !local_names.contains(e.parent)) {
                e.parent.clear();
            }
        }
        for (ScenePrefabInstance& pi : proxy.prefab_instances) {
            if (!pi.parent.empty() && !local_names.contains(pi.parent)) {
                pi.parent.clear();
            }
        }
    }
    return validate_scene(proxy);
}

std::vector<std::string> extract_prefab_dependencies(const PrefabDocument& doc) {
    std::vector<std::string> deps;
    std::unordered_set<std::string> seen;
    auto add_dep = [&](std::string_view uri) {
        if (uri.empty() || uri.starts_with("proc://") || uri.starts_with("tex://") ||
            uri.starts_with("audio://") || uri.starts_with("data:")) {
            return;
        }
        if (seen.emplace(uri).second) {
            deps.emplace_back(uri);
        }
    };

    add_dep(doc.base_uri);

    SceneDocument proxy{};
    proxy.entities = doc.entities;
    proxy.prefab_instances = doc.prefab_instances;
    for (const std::string& d : extract_scene_dependencies(proxy)) {
        add_dep(d);
    }

    for (const PrefabOverride& ov : doc.base_overrides) {
        if (ov.remove_component) continue;
        if (ov.value.is_string() &&
            (ov.field_path == "mesh" ||
             ov.field_path == "material_graph" ||
             ov.field_path == "material.albedo_tex" ||
             ov.field_path == "material.normal_tex" ||
             ov.field_path == "material.orm_tex" ||
             ov.field_path == "material.emissive_tex" ||
             ov.field_path == "audio.uri" ||
             ov.field_path == "script.uri" ||
             ov.field_path == "skeleton.uri" ||
             ov.field_path == "skeleton.anim_graph" ||
             ov.field_path == "ai_agent.behavior_tree" ||
             ov.field_path == "particle_emitter.texture_uri" ||
             ov.field_path == "particle_emitter.vfx_uri" ||
             ov.field_path == "terrain.heightmap_uri" ||
             ov.field_path == "terrain.heightmap" ||
             ov.field_path == "foliage.foliage_uri" ||
             ov.field_path == "foliage.uri" ||
             (ov.field_path.starts_with("foliage.layer.") &&
              (ov.field_path.ends_with(".mesh") || ov.field_path.ends_with(".albedo_tex"))))) {
            add_dep(ov.value.string_val);
        } else if (ov.value.is_object()) {
            if (const auto* u = ov.value.find("uri"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("anim_graph"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("behavior_tree"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("texture_uri"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("vfx_uri"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("heightmap_uri"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("foliage_uri"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("albedo_tex"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("normal_tex"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("orm_tex"); u && u->is_string()) add_dep(u->string_val);
            if (const auto* u = ov.value.find("emissive_tex"); u && u->is_string()) add_dep(u->string_val);
        }
    }
    return deps;
}

Result<std::vector<std::string>> extract_prefab_dependencies(const std::filesystem::path& prefab_path) {
    auto doc = load_stprefab(prefab_path);
    if (!doc) {
        return std::unexpected(doc.error());
    }
    return extract_prefab_dependencies(*doc);
}

Status apply_prefab_override(SceneEntity& entity,
                             const PrefabOverride& ov,
                             const std::filesystem::path& override_base_dir,
                             const std::filesystem::path& target_base_dir) {
    const std::string_view fp = ov.field_path;
    if (fp.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "PrefabOverride field_path cannot be empty"));
    }

    if (ov.remove_component) {
        if (fp == "mesh") {
            entity.mesh.clear();
            return {};
        }
        if (fp == "material_graph") {
            entity.material_graph_uri.clear();
            return {};
        }
        if (fp == "material") {
            entity.material.reset();
            return {};
        }
        if (fp == "physics") {
            entity.physics.reset();
            return {};
        }
        if (fp == "character_controller") {
            entity.character_controller.reset();
            return {};
        }
        if (fp == "nav_agent") {
            entity.nav_agent.reset();
            return {};
        }
        if (fp == "nav_obstacle") {
            entity.nav_obstacle.reset();
            return {};
        }
        if (fp == "particle_emitter") {
            entity.particle_emitter.reset();
            return {};
        }
        if (fp == "particle_emitter.vfx_uri" || fp == "particle_emitter.vfx") {
            if (entity.particle_emitter) entity.particle_emitter->vfx_uri.clear();
            return {};
        }
        if (fp == "audio") {
            entity.audio.reset();
            return {};
        }
        if (fp == "script") {
            entity.script.reset();
            return {};
        }
        if (fp == "skeleton") {
            entity.skeleton.reset();
            return {};
        }
        if (fp == "skeleton.anim_graph") {
            if (entity.skeleton) entity.skeleton->anim_graph_uri.clear();
            return {};
        }
        if (fp == "network") {
            entity.network.reset();
            return {};
        }
        if (fp == "ai_agent") {
            entity.ai_agent.reset();
            return {};
        }
        if (fp == "ai_agent.behavior_tree") {
            if (entity.ai_agent) entity.ai_agent->behavior_tree_uri.clear();
            return {};
        }
        if (fp == "terrain") {
            entity.terrain.reset();
            return {};
        }
        if (fp == "terrain.heightmap_uri" || fp == "terrain.heightmap") {
            if (entity.terrain) entity.terrain->heightmap_uri.clear();
            return {};
        }
        if (fp == "foliage") {
            entity.foliage.reset();
            return {};
        }
        if (fp == "foliage.foliage_uri" || fp == "foliage.uri") {
            if (entity.foliage) entity.foliage->foliage_uri.clear();
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Unknown component for remove_component override: " + std::string(fp)));
    }

    auto maybe_rebase = [&](const std::string& uri) -> std::string {
        return override_base_dir.empty() ? uri : rebase_relative_uri(uri, override_base_dir, target_base_dir);
    };

    // Entity top-level fields
    if (fp == "name") {
        if (!ov.value.is_string() || ov.value.string_val.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Override 'name' expects non-empty string"));
        }
        entity.name = ov.value.string_val;
        return {};
    }
    if (fp == "pos") {
        auto r = json_val_to_f3(ov.value, fp);
        if (!r) return std::unexpected(r.error());
        entity.pos = *r;
        return {};
    }
    if (fp == "rot") {
        auto r = json_val_to_f3(ov.value, fp);
        if (!r) return std::unexpected(r.error());
        entity.rot = *r;
        return {};
    }
    if (fp == "scale") {
        auto r = json_val_to_f3(ov.value, fp);
        if (!r) return std::unexpected(r.error());
        if (!(r->x > 0.0f && r->y > 0.0f && r->z > 0.0f)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Override 'scale' must be strictly positive"));
        }
        entity.scale = *r;
        return {};
    }
    if (fp == "mesh") {
        if (!ov.value.is_string()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Override 'mesh' expects string"));
        }
        entity.mesh = maybe_rebase(ov.value.string_val);
        return {};
    }
    if (fp == "material_graph") {
        if (!ov.value.is_string()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Override 'material_graph' expects string"));
        }
        entity.material_graph_uri = maybe_rebase(ov.value.string_val);
        return {};
    }
    if (fp == "visible") {
        if (!ov.value.is_bool()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Override 'visible' expects bool"));
        }
        entity.visible = ov.value.bool_val;
        return {};
    }

    // Full component object replacement (e.g. field="material", value={...})
    if (fp == "material" || fp == "physics" || fp == "character_controller" ||
        fp == "nav_agent" || fp == "nav_obstacle" || fp == "particle_emitter" ||
        fp == "audio" || fp == "script" || fp == "skeleton" || fp == "network" || fp == "ai_agent") {
        JsonValue wrapper = JsonValue::make_object();
        wrapper.set("name", entity.name.empty() ? std::string("_") : entity.name);
        wrapper.set(fp, ov.value);
        auto parsed = entity_from_json(wrapper);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }
        rebase_entity_uris(*parsed, override_base_dir, target_base_dir);
        if (fp == "material") entity.material = parsed->material;
        else if (fp == "physics") entity.physics = parsed->physics;
        else if (fp == "character_controller") entity.character_controller = parsed->character_controller;
        else if (fp == "nav_agent") entity.nav_agent = parsed->nav_agent;
        else if (fp == "nav_obstacle") entity.nav_obstacle = parsed->nav_obstacle;
        else if (fp == "particle_emitter") entity.particle_emitter = parsed->particle_emitter;
        else if (fp == "audio") entity.audio = parsed->audio;
        else if (fp == "script") entity.script = parsed->script;
        else if (fp == "skeleton") entity.skeleton = parsed->skeleton;
        else if (fp == "network") entity.network = parsed->network;
        else if (fp == "ai_agent") entity.ai_agent = parsed->ai_agent;
        return {};
    }

    // Material subfields
    if (fp.starts_with("material.")) {
        if (!entity.material) entity.material = SceneMaterial{};
        const std::string_view sub = fp.substr(9);
        if (sub == "albedo") {
            auto r = json_val_to_f4(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->albedo = *r;
            return {};
        }
        if (sub == "roughness") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->roughness = *r;
            return {};
        }
        if (sub == "metallic") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->metallic = *r;
            return {};
        }
        if (sub == "emissive") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->emissive = *r;
            return {};
        }
        if (sub == "emissive_color") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->emissive_color = *r;
            return {};
        }
        if (sub == "flags") {
            if (!ov.value.is_number()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected numeric flags"));
            entity.material->flags = static_cast<uint32_t>(std::max(0.0, ov.value.number_val));
            return {};
        }
        if (sub == "albedo_tex" || sub == "normal_tex" || sub == "orm_tex" || sub == "emissive_tex") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected texture URI string"));
            const std::string rebased = maybe_rebase(ov.value.string_val);
            if (sub == "albedo_tex") entity.material->albedo_tex = rebased;
            else if (sub == "normal_tex") entity.material->normal_tex = rebased;
            else if (sub == "orm_tex") entity.material->orm_tex = rebased;
            else entity.material->emissive_tex = rebased;
            return {};
        }
        if (sub == "clearcoat") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->clearcoat = *r;
            return {};
        }
        if (sub == "clearcoat_roughness") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->clearcoat_roughness = *r;
            return {};
        }
        if (sub == "sheen") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->sheen = *r;
            return {};
        }
        if (sub == "sheen_color") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->sheen_color = *r;
            return {};
        }
        if (sub == "subsurface") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->subsurface = *r;
            return {};
        }
        if (sub == "subsurface_color") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->subsurface_color = *r;
            return {};
        }
        if (sub == "alpha_mode") {
            if (ov.value.is_string()) {
                if (ov.value.string_val == "opaque" || ov.value.string_val == "OPAQUE") entity.material->alpha_mode = 0u;
                else if (ov.value.string_val == "mask" || ov.value.string_val == "MASK") entity.material->alpha_mode = 1u;
                else if (ov.value.string_val == "blend" || ov.value.string_val == "BLEND") entity.material->alpha_mode = 2u;
                else return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown alpha_mode override: " + ov.value.string_val));
                return {};
            }
            if (ov.value.is_number()) {
                const double d = ov.value.number_val;
                const double r = std::round(d);
                if (!std::isfinite(d) || std::abs(d - r) > 1e-6 || r < 0.0 || r > 2.0) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "alpha_mode override must be integer 0..2"));
                }
                entity.material->alpha_mode = static_cast<uint8_t>(r);
                return {};
            }
            return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string or int for alpha_mode override"));
        }
        if (sub == "alpha_cutoff") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.material->alpha_cutoff = *r;
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown material override field: " + std::string(fp)));
    }

    // Physics subfields
    if (fp.starts_with("physics.")) {
        if (!entity.physics) entity.physics = ScenePhysics{};
        const std::string_view sub = fp.substr(8);
        if (sub == "body") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string physics.body"));
            auto bt = parse_body_type(ov.value.string_val);
            if (!bt) return std::unexpected(bt.error());
            entity.physics->body = *bt;
            return {};
        }
        if (sub == "shape") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string physics.shape"));
            auto st = parse_shape_type(ov.value.string_val);
            if (!st) return std::unexpected(st.error());
            entity.physics->shape = *st;
            return {};
        }
        if (sub == "mass") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->mass = *r;
            return {};
        }
        if (sub == "restitution") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->restitution = *r;
            return {};
        }
        if (sub == "friction") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->friction = *r;
            return {};
        }
        if (sub == "linear_damping") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->linear_damping = *r;
            return {};
        }
        if (sub == "angular_damping") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->angular_damping = *r;
            return {};
        }
        if (sub == "half_extents") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->half_extents = *r;
            return {};
        }
        if (sub == "radius") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->radius = *r;
            return {};
        }
        if (sub == "half_height") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->half_height = *r;
            return {};
        }
        if (sub == "plane_normal") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->plane_normal = *r;
            return {};
        }
        if (sub == "plane_offset") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.physics->plane_offset = *r;
            return {};
        }
        if (sub == "collision_layer" && ov.value.is_number()) {
            entity.physics->collision_layer = static_cast<uint32_t>(std::clamp(ov.value.number_val, 0.0, 4294967295.0));
            return {};
        }
        if (sub == "collision_mask" && ov.value.is_number()) {
            entity.physics->collision_mask = static_cast<uint32_t>(std::clamp(ov.value.number_val, 0.0, 4294967295.0));
            return {};
        }
        if (sub == "is_trigger" && ov.value.is_bool()) {
            entity.physics->is_trigger = ov.value.bool_val;
            return {};
        }
        if (sub == "enable_ccd" && ov.value.is_bool()) {
            entity.physics->enable_ccd = ov.value.bool_val;
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown physics override field: " + std::string(fp)));
    }

    // CharacterController subfields
    if (fp.starts_with("character_controller.")) {
        if (!entity.character_controller) entity.character_controller = SceneCharacterController{};
        const std::string_view sub = fp.substr(21);
        if (sub == "radius") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.character_controller->radius = *r;
            return {};
        }
        if (sub == "half_height") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.character_controller->half_height = *r;
            return {};
        }
        if (sub == "max_slope_deg") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.character_controller->max_slope_deg = *r;
            return {};
        }
        if (sub == "step_height") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.character_controller->step_height = *r;
            return {};
        }
        if (sub == "skin_width") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.character_controller->skin_width = *r;
            return {};
        }
        if (sub == "collision_layer" && ov.value.is_number()) {
            entity.character_controller->collision_layer = static_cast<uint32_t>(std::clamp(ov.value.number_val, 0.0, 4294967295.0));
            return {};
        }
        if (sub == "collision_mask" && ov.value.is_number()) {
            entity.character_controller->collision_mask = static_cast<uint32_t>(std::clamp(ov.value.number_val, 0.0, 4294967295.0));
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown character_controller override field: " + std::string(fp)));
    }

    // NavAgent subfields
    if (fp.starts_with("nav_agent.")) {
        if (!entity.nav_agent) entity.nav_agent = SceneNavAgent{};
        const std::string_view sub = fp.substr(10);
        if (sub == "radius") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_agent->radius = *r;
            return {};
        }
        if (sub == "height") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_agent->height = *r;
            return {};
        }
        if (sub == "max_speed") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_agent->max_speed = *r;
            return {};
        }
        if (sub == "max_acceleration") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_agent->max_acceleration = *r;
            return {};
        }
        if (sub == "target") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_agent->target = *r;
            entity.nav_agent->has_target = true;
            return {};
        }
        if (sub == "has_target" && ov.value.is_bool()) {
            entity.nav_agent->has_target = ov.value.bool_val;
            return {};
        }
        if (sub == "enabled" && ov.value.is_bool()) {
            entity.nav_agent->enabled = ov.value.bool_val;
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown nav_agent override field: " + std::string(fp)));
    }

    // AiAgent subfields
    if (fp.starts_with("ai_agent.")) {
        if (!entity.ai_agent) entity.ai_agent = SceneAiAgent{};
        const std::string_view sub = fp.substr(9);
        if (sub == "behavior_tree") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string ai_agent.behavior_tree"));
            entity.ai_agent->behavior_tree_uri = maybe_rebase(ov.value.string_val);
            return {};
        }
        if (sub == "sight_range") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->sight_range = *r;
            return {};
        }
        if (sub == "fov_deg") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->fov_deg = *r;
            return {};
        }
        if (sub == "eye_height") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->eye_height = *r;
            return {};
        }
        if (sub == "hearing_range") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->hearing_range = *r;
            return {};
        }
        if (sub == "hearing_threshold") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->hearing_threshold = *r;
            return {};
        }
        if (sub == "memory_duration") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->memory_duration_sec = *r;
            return {};
        }
        if (sub == "los_mask") {
            if (!ov.value.is_number() || !std::isfinite(ov.value.number_val) ||
                ov.value.number_val < 0.0 ||
                ov.value.number_val > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
                std::floor(ov.value.number_val) != ov.value.number_val) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Expected uint32 ai_agent.los_mask"));
            }
            entity.ai_agent->los_collision_mask = static_cast<uint32_t>(ov.value.number_val);
            return {};
        }
        if (sub == "team") {
            if (!ov.value.is_number() || !std::isfinite(ov.value.number_val) ||
                ov.value.number_val < 0.0 ||
                ov.value.number_val > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
                std::floor(ov.value.number_val) != ov.value.number_val) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Expected uint32 ai_agent.team"));
            }
            entity.ai_agent->team_id = static_cast<uint32_t>(ov.value.number_val);
            return {};
        }
        if (sub == "patrol_a") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->patrol_a = *r;
            entity.ai_agent->has_patrol = true;
            return {};
        }
        if (sub == "patrol_b") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.ai_agent->patrol_b = *r;
            entity.ai_agent->has_patrol = true;
            return {};
        }
        if (sub == "has_patrol" && ov.value.is_bool()) {
            entity.ai_agent->has_patrol = ov.value.bool_val;
            return {};
        }
        if (sub == "enabled" && ov.value.is_bool()) {
            entity.ai_agent->enabled = ov.value.bool_val;
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown ai_agent override field: " + std::string(fp)));
    }

    // NavObstacle subfields
    if (fp.starts_with("nav_obstacle.")) {
        if (!entity.nav_obstacle) entity.nav_obstacle = SceneNavObstacle{};
        const std::string_view sub = fp.substr(13);
        if (sub == "shape" && ov.value.is_string()) {
            if (ov.value.string_val == "box") entity.nav_obstacle->shape = 0u;
            else if (ov.value.string_val == "cylinder") entity.nav_obstacle->shape = 1u;
            else return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid nav_obstacle.shape: " + ov.value.string_val));
            return {};
        }
        if (sub == "half_extents") {
            auto r = json_val_to_f3(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_obstacle->half_extents = *r;
            return {};
        }
        if (sub == "radius") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_obstacle->radius = *r;
            return {};
        }
        if (sub == "height") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.nav_obstacle->height = *r;
            return {};
        }
        if (sub == "carve" && ov.value.is_bool()) {
            entity.nav_obstacle->carve = ov.value.bool_val;
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown nav_obstacle override field: " + std::string(fp)));
    }

    // ParticleEmitter subfields
    if (fp.starts_with("particle_emitter.")) {
        if (!entity.particle_emitter) entity.particle_emitter = SceneParticleEmitter{};
        const std::string_view sub = fp.substr(17);
        auto safe_ov_u32 = [](const JsonValue& v, uint32_t& out) noexcept -> bool {
            if (!v.is_number() || !std::isfinite(v.number_val) || v.number_val < 0.0 || v.number_val > 4294967295.0) return false;
            out = static_cast<uint32_t>(v.number_val);
            return true;
        };
        if (sub == "seed" && safe_ov_u32(ov.value, entity.particle_emitter->seed)) return {};
        if (sub == "max_particles" && safe_ov_u32(ov.value, entity.particle_emitter->max_particles)) return {};
        if (sub == "spawn_rate") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->spawn_rate = *r; return {}; }
        if (sub == "burst_count" && safe_ov_u32(ov.value, entity.particle_emitter->burst_count)) return {};
        if (sub == "burst_interval") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->burst_interval = *r; return {}; }
        if (sub == "lifetime_min") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->lifetime_min = *r; return {}; }
        if (sub == "lifetime_max") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->lifetime_max = *r; return {}; }
        if (sub == "shape" && ov.value.is_string()) {
            if (ov.value.string_val == "point") entity.particle_emitter->shape = 0u;
            else if (ov.value.string_val == "sphere") entity.particle_emitter->shape = 1u;
            else if (ov.value.string_val == "cone") entity.particle_emitter->shape = 2u;
            else if (ov.value.string_val == "box") entity.particle_emitter->shape = 3u;
            else if (ov.value.string_val == "circle") entity.particle_emitter->shape = 4u;
            else return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid particle_emitter.shape: " + ov.value.string_val));
            return {};
        }
        if (sub == "shape_radius") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->shape_radius = *r; return {}; }
        if (sub == "cone_angle_deg") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->cone_angle_deg = *r; return {}; }
        if (sub == "box_extents") { auto r = json_val_to_f3(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->box_extents = *r; return {}; }
        if (sub == "emit_direction") { auto r = json_val_to_f3(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->emit_direction = *r; return {}; }
        if (sub == "speed_min") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->speed_min = *r; return {}; }
        if (sub == "speed_max") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->speed_max = *r; return {}; }
        if (sub == "spread_deg") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->spread_deg = *r; return {}; }
        if (sub == "gravity_scale") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->gravity_scale = *r; return {}; }
        if (sub == "drag") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->drag = *r; return {}; }
        if (sub == "soft_fade_dist") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->soft_fade_dist = *r; return {}; }
        if (sub == "space" && ov.value.is_string()) {
            if (ov.value.string_val == "world") entity.particle_emitter->space = 0u;
            else if (ov.value.string_val == "local") entity.particle_emitter->space = 1u;
            else return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid particle_emitter.space"));
            return {};
        }
        if (sub == "blend_mode" && ov.value.is_string()) {
            if (ov.value.string_val == "additive") entity.particle_emitter->blend_mode = 0u;
            else if (ov.value.string_val == "alpha" || ov.value.string_val == "alpha_blend") entity.particle_emitter->blend_mode = 1u;
            else return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid particle_emitter.blend_mode"));
            return {};
        }
        if (sub == "sub_emitter_trigger" && ov.value.is_string()) {
            if (ov.value.string_val == "none") entity.particle_emitter->sub_emitter_trigger = 0u;
            else if (ov.value.string_val == "on_death") entity.particle_emitter->sub_emitter_trigger = 1u;
            else if (ov.value.string_val == "on_birth") entity.particle_emitter->sub_emitter_trigger = 2u;
            else return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid particle_emitter.sub_emitter_trigger"));
            return {};
        }
        if (sub == "sub_emitter_count" && safe_ov_u32(ov.value, entity.particle_emitter->sub_emitter_count)) return {};
        if (sub == "sub_emitter_target" && ov.value.is_string()) { entity.particle_emitter->sub_emitter_target = ov.value.string_val; return {}; }
        if (sub == "ribbon_enabled" && ov.value.is_bool()) { entity.particle_emitter->ribbon_enabled = ov.value.bool_val; return {}; }
        if (sub == "ribbon_max_points" && safe_ov_u32(ov.value, entity.particle_emitter->ribbon_max_points)) return {};
        if (sub == "ribbon_lifetime") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->ribbon_lifetime = *r; return {}; }
        if (sub == "ribbon_width_start") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->ribbon_width_start = *r; return {}; }
        if (sub == "ribbon_width_end") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.particle_emitter->ribbon_width_end = *r; return {}; }
        if (sub == "texture_uri" && ov.value.is_string()) { entity.particle_emitter->texture_uri = maybe_rebase(ov.value.string_val); return {}; }
        if ((sub == "vfx_uri" || sub == "vfx") && ov.value.is_string()) { entity.particle_emitter->vfx_uri = maybe_rebase(ov.value.string_val); return {}; }
        if (sub == "looping" && ov.value.is_bool()) { entity.particle_emitter->looping = ov.value.bool_val; return {}; }
        if (sub == "enabled" && ov.value.is_bool()) { entity.particle_emitter->enabled = ov.value.bool_val; return {}; }
        if (sub == "use_gpu_compute" && ov.value.is_bool()) { entity.particle_emitter->use_gpu_compute = ov.value.bool_val; return {}; }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown particle_emitter override field: " + std::string(fp)));
    }

    // Terrain subfields
    if (fp == "terrain") {
        if (ov.remove_component) {
            entity.terrain.reset();
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Use terrain.<field> overrides for terrain properties"));
    }
    if (fp.starts_with("terrain.")) {
        if (!entity.terrain) entity.terrain = SceneTerrain{};
        const std::string_view sub = fp.substr(8);
        if (sub == "heightmap_uri" && ov.value.is_string()) { entity.terrain->heightmap_uri = maybe_rebase(ov.value.string_val); return {}; }
        if (sub == "height_scale") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.terrain->height_scale = *r; return {}; }
        if (sub == "world_size_x") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.terrain->world_size_x = *r; return {}; }
        if (sub == "world_size_z") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.terrain->world_size_z = *r; return {}; }
        if (sub == "lod_distance_scale") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.terrain->lod_distance_scale = *r; return {}; }
        if (sub == "skirt_depth") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.terrain->skirt_depth = *r; return {}; }
        if (sub == "visible" && ov.value.is_bool()) { entity.terrain->visible = ov.value.bool_val; return {}; }
        if (sub == "cast_shadows" && ov.value.is_bool()) { entity.terrain->cast_shadows = ov.value.bool_val; return {}; }
        if (sub == "enable_collider" && ov.value.is_bool()) { entity.terrain->enable_collider = ov.value.bool_val; return {}; }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown terrain override field: " + std::string(fp)));
    }
    if (fp == "foliage") {
        if (ov.remove_component) {
            entity.foliage.reset();
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Use foliage.<field> overrides for foliage properties"));
    }
    if (fp.starts_with("foliage.")) {
        if (!entity.foliage) entity.foliage = SceneFoliage{};
        const std::string_view sub = fp.substr(8);
        if ((sub == "foliage_uri" || sub == "uri") && ov.value.is_string()) { entity.foliage->foliage_uri = maybe_rebase(ov.value.string_val); return {}; }
        if (sub == "terrain_entity" && ov.value.is_string()) { entity.foliage->terrain_entity = ov.value.string_val; return {}; }
        if (sub == "visible" && ov.value.is_bool()) { entity.foliage->visible = ov.value.bool_val; return {}; }
        if (sub == "cast_shadows" && ov.value.is_bool()) { entity.foliage->cast_shadows = ov.value.bool_val; return {}; }
        if (sub == "global_wind_strength") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.foliage->global_wind_strength = *r; return {}; }
        if (sub == "global_cull_scale") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); entity.foliage->global_cull_scale = *r; return {}; }
        if (sub.starts_with("layer.")) {
            const std::string_view rest = sub.substr(6);
            const size_t dot = rest.find('.');
            if (dot == std::string_view::npos || dot == 0u || dot + 1u >= rest.size()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid foliage.layer.<idx>.<field>: " + std::string(fp)));
            }
            size_t idx = 0u;
            for (char c : rest.substr(0, dot)) {
                if (c < '0' || c > '9') {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid foliage layer index in: " + std::string(fp)));
                }
                idx = idx * 10u + static_cast<size_t>(c - '0');
                if (idx >= 64u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Foliage layer index out of range: " + std::string(fp)));
                }
            }
            if (idx >= entity.foliage->layers.size()) {
                entity.foliage->layers.resize(idx + 1u);
            }
            SceneFoliageLayer& fl = entity.foliage->layers[idx];
            const std::string_view lfield = rest.substr(dot + 1u);
            if (lfield == "name" && ov.value.is_string()) { fl.name = ov.value.string_val; return {}; }
            if (lfield == "mesh" && ov.value.is_string()) { fl.mesh = maybe_rebase(ov.value.string_val); return {}; }
            if (lfield == "albedo_tex" && ov.value.is_string()) { fl.albedo_tex = maybe_rebase(ov.value.string_val); return {}; }
            if (lfield == "albedo") { auto r = json_val_to_f4(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.albedo = *r; return {}; }
            if (lfield == "roughness") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.roughness = *r; return {}; }
            if (lfield == "metallic") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.metallic = *r; return {}; }
            if (lfield == "alpha_cutoff") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.alpha_cutoff = *r; return {}; }
            if (lfield == "min_spacing") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.min_spacing = *r; return {}; }
            if (lfield == "density_scale") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.density_scale = *r; return {}; }
            if (lfield == "min_height") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.min_height = *r; return {}; }
            if (lfield == "max_height") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.max_height = *r; return {}; }
            if (lfield == "max_slope_deg") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.max_slope_deg = *r; return {}; }
            if (lfield == "min_splat_weight") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.min_splat_weight = *r; return {}; }
            if (lfield == "min_scale") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.min_scale = *r; return {}; }
            if (lfield == "max_scale") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.max_scale = *r; return {}; }
            if (lfield == "align_to_normal") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.align_to_normal = *r; return {}; }
            if (lfield == "wind_strength") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.wind_strength = *r; return {}; }
            if (lfield == "wind_frequency") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.wind_frequency = *r; return {}; }
            if (lfield == "cull_distance") { auto r = json_val_to_f1(ov.value, fp); if (!r) return std::unexpected(r.error()); fl.cull_distance = *r; return {}; }
            if (lfield == "seed" && ov.value.is_number() && std::isfinite(ov.value.number_val) &&
                ov.value.number_val >= 0.0 && ov.value.number_val <= static_cast<double>(UINT32_MAX)) {
                fl.seed = static_cast<uint32_t>(ov.value.number_val);
                return {};
            }
            if (lfield == "visible" && ov.value.is_bool()) { fl.visible = ov.value.bool_val; return {}; }
            if (lfield == "cast_shadows" && ov.value.is_bool()) { fl.cast_shadows = ov.value.bool_val; return {}; }
            if (lfield == "double_sided" && ov.value.is_bool()) { fl.double_sided = ov.value.bool_val; return {}; }
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown foliage override field: " + std::string(fp)));
    }

    // Audio subfields
    if (fp.starts_with("audio.")) {
        if (!entity.audio) entity.audio = SceneAudio{};
        const std::string_view sub = fp.substr(6);
        if (sub == "uri") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string audio.uri"));
            entity.audio->uri = maybe_rebase(ov.value.string_val);
            return {};
        }
        if (sub == "volume") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.audio->volume = *r;
            return {};
        }
        if (sub == "pitch") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.audio->pitch = *r;
            return {};
        }
        if (sub == "min_distance") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.audio->min_distance = *r;
            return {};
        }
        if (sub == "max_distance") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.audio->max_distance = *r;
            return {};
        }
        if (sub == "looping" && ov.value.is_bool()) { entity.audio->looping = ov.value.bool_val; return {}; }
        if (sub == "spatial" && ov.value.is_bool()) { entity.audio->spatial = ov.value.bool_val; return {}; }
        if (sub == "playing" && ov.value.is_bool()) { entity.audio->playing = ov.value.bool_val; return {}; }
        if (sub == "streamed" && ov.value.is_bool()) { entity.audio->streamed = ov.value.bool_val; return {}; }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown/invalid audio override field: " + std::string(fp)));
    }

    // Script subfields
    if (fp.starts_with("script.")) {
        if (!entity.script) entity.script = SceneScript{};
        const std::string_view sub = fp.substr(7);
        if (sub == "uri") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string script.uri"));
            entity.script->uri = maybe_rebase(ov.value.string_val);
            return {};
        }
        if (sub == "kind") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string script.kind"));
            entity.script->kind = ov.value.string_val;
            return {};
        }
        if (sub == "enabled" && ov.value.is_bool()) { entity.script->enabled = ov.value.bool_val; return {}; }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown/invalid script override field: " + std::string(fp)));
    }

    // Skeleton subfields
    if (fp.starts_with("skeleton.")) {
        if (!entity.skeleton) entity.skeleton = SceneSkeleton{};
        const std::string_view sub = fp.substr(9);
        if (sub == "uri") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string skeleton.uri"));
            entity.skeleton->uri = maybe_rebase(ov.value.string_val);
            return {};
        }
        if (sub == "anim_graph") {
            if (!ov.value.is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, "Expected string skeleton.anim_graph"));
            entity.skeleton->anim_graph_uri = maybe_rebase(ov.value.string_val);
            return {};
        }
        if (sub == "clip" && ov.value.is_number()) {
            entity.skeleton->clip = static_cast<uint32_t>(std::max(0.0, ov.value.number_val));
            return {};
        }
        if (sub == "speed") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.skeleton->speed = *r;
            return {};
        }
        if (sub == "playing" && ov.value.is_bool()) { entity.skeleton->playing = ov.value.bool_val; return {}; }
        if (sub == "looping" && ov.value.is_bool()) { entity.skeleton->looping = ov.value.bool_val; return {}; }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown/invalid skeleton override field: " + std::string(fp)));
    }

    // Network subfields
    if (fp.starts_with("network.")) {
        if (!entity.network) entity.network = SceneNetwork{};
        const std::string_view sub = fp.substr(8);
        if (sub == "net_id" && ov.value.is_number()) {
            entity.network->net_id = static_cast<uint32_t>(std::max(0.0, ov.value.number_val));
            return {};
        }
        if (sub == "owner_client_id" && ov.value.is_number()) {
            entity.network->owner_client_id = static_cast<uint32_t>(std::max(0.0, ov.value.number_val));
            return {};
        }
        if (sub == "interest_radius") {
            auto r = json_val_to_f1(ov.value, fp);
            if (!r) return std::unexpected(r.error());
            entity.network->interest_radius = *r;
            return {};
        }
        if (sub == "authority" && ov.value.is_number()) {
            entity.network->authority = static_cast<uint8_t>(std::clamp(ov.value.number_val, 0.0, 255.0));
            return {};
        }
        if (sub == "replicated" && ov.value.is_bool()) {
            entity.network->replicated = ov.value.bool_val;
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown/invalid network override field: " + std::string(fp)));
    }

    return std::unexpected(make_error(ErrorCode::ValidationError,
                                      "Unsupported prefab override field_path: " + std::string(fp)));
}

Result<std::vector<FlattenedPrefabEntity>> flatten_prefab(
    const std::filesystem::path& prefab_path,
    const std::filesystem::path& target_base_dir,
    const assets::AssetDatabase* db,
    std::vector<std::filesystem::path>* out_prefab_files) {
    std::vector<std::string> active_stack;
    std::unordered_set<std::string> seen;
    return flatten_prefab_recursive(
        prefab_path, target_base_dir, db, 1u, active_stack, seen, out_prefab_files);
}

Result<ResolvedScenePrefabs> resolve_scene_prefabs(const SceneDocument& doc,
                                                   const std::filesystem::path& base_dir,
                                                   const assets::AssetDatabase* db) {
    SceneDocument working = doc;
    if (auto mst = migrate_scene_document(working); !mst) {
        return std::unexpected(mst.error());
    }
    ensure_scene_entity_ids(working);

    if (auto vst = validate_scene(working); !vst) {
        return std::unexpected(vst.error());
    }

    ResolvedScenePrefabs result{};
    result.expanded_doc.schema_version = working.schema_version;
    result.expanded_doc.name = working.name;
    result.expanded_doc.settings = working.settings;
    result.expanded_doc.cameras = working.cameras;
    result.expanded_doc.lights = working.lights;
    result.expanded_doc.entities = working.entities;

    if (working.prefab_instances.empty()) {
        return result;
    }

    std::unordered_set<std::string> seen_prefab_files;
    // Cache flattened templates per canonical prefab path so 100+ instances of the same
    // prefab only parse & flatten the .stprefab chain from disk ONCE!
    std::unordered_map<std::string, std::vector<FlattenedPrefabEntity>> template_cache;

    for (const ScenePrefabInstance& inst : working.prefab_instances) {
        auto ppath = resolve_prefab_uri_path(inst.prefab_uri, base_dir, db);
        if (!ppath) {
            return std::unexpected(ppath.error());
        }
        const std::string pkey = ppath->generic_string();

        auto cache_it = template_cache.find(pkey);
        if (cache_it == template_cache.end()) {
            std::vector<std::string> active_stack;
            auto flat_res = flatten_prefab_recursive(
                *ppath, base_dir, db, 1u, active_stack, seen_prefab_files, &result.prefab_files);
            if (!flat_res) {
                return std::unexpected(flat_res.error());
            }
            cache_it = template_cache.emplace(pkey, std::move(*flat_res)).first;
        }

        std::vector<FlattenedPrefabEntity> inst_entries = cache_it->second;

        size_t root_count = 0;
        for (const FlattenedPrefabEntity& fe : inst_entries) {
            if (fe.local_parent.empty()) ++root_count;
        }

        // Compose instance TRS onto root(s) FIRST, then apply per-instance overrides
        for (FlattenedPrefabEntity& fe : inst_entries) {
            if (fe.local_parent.empty()) {
                compose_instance_transform_on_root(fe.entity, inst.pos, inst.rot, inst.scale);
            }
        }

        std::unordered_set<size_t> instance_name_overridden;
        for (const PrefabOverride& ov : inst.overrides) {
            FlattenedPrefabEntity* tgt = find_override_target(inst_entries, ov);
            if (!tgt) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Scene prefab_instance '" + inst.name + "' override target not found: " +
                    (ov.target_path.empty() ? ov.target_local_id.to_string() : ov.target_path)));
            }
            if (auto st = apply_prefab_override(tgt->entity, ov, base_dir, base_dir); !st) {
                return std::unexpected(st.error());
            }
            if (!ov.remove_component && ov.field_path == "name") {
                instance_name_overridden.insert(static_cast<size_t>(tgt - inst_entries.data()));
            }
        }

        // Build final scene entity names & parent links. Variant/nested renames stay scoped
        // under `inst.name + "/..."` so multiple instances of a variant never collide; only an
        // explicit scene-instance `field: "name"` override produces an unscoped scene name.
        std::unordered_map<std::string, std::string> path_to_scene_name;
        path_to_scene_name.reserve(inst_entries.size());
        for (size_t idx = 0; idx < inst_entries.size(); ++idx) {
            const FlattenedPrefabEntity& fe = inst_entries[idx];
            const std::string default_name = (root_count == 1 && fe.local_parent.empty())
                ? inst.name
                : (inst.name + "/" + fe.local_path);
            const bool explicit_inst_rename =
                instance_name_overridden.contains(idx) && !fe.entity.name.empty();
            path_to_scene_name.emplace(fe.local_path, explicit_inst_rename ? fe.entity.name : default_name);
        }

        for (FlattenedPrefabEntity& fe : inst_entries) {
            SceneEntity out_ent = std::move(fe.entity);
            out_ent.id = EntityId::derive(inst.instance_id, fe.local_id);
            out_ent.name = path_to_scene_name.at(fe.local_path);
            out_ent.parent = fe.local_parent.empty()
                ? inst.parent
                : path_to_scene_name.at(fe.local_parent);
            result.expanded_doc.entities.push_back(std::move(out_ent));
        }
    }

    if (auto vst = validate_scene(result.expanded_doc); !vst) {
        return std::unexpected(vst.error());
    }

    std::sort(result.prefab_files.begin(), result.prefab_files.end());
    return result;
}

Result<std::vector<std::filesystem::path>> collect_scene_prefab_files(
    const SceneDocument& doc,
    const std::filesystem::path& base_dir,
    const assets::AssetDatabase* db) {
    if (doc.prefab_instances.empty()) {
        return std::vector<std::filesystem::path>{};
    }
    auto resolved = resolve_scene_prefabs(doc, base_dir, db);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }
    return std::move(resolved->prefab_files);
}

} // namespace stratum::scene
