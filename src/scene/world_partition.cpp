#include "stratum/scene/world_partition.hpp"

#include "stratum/core/os.hpp"
#include "stratum/scene/prefab.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>

namespace stratum::scene {

namespace {

bool finite_f(float v) noexcept {
    return std::isfinite(v);
}

bool finite_f2(Float2 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool finite_f4(Float4 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

bool valid_aabb(const AABB& b) noexcept {
    return std::isfinite(b.min.x) && std::isfinite(b.min.y) && std::isfinite(b.min.z) &&
           std::isfinite(b.max.x) && std::isfinite(b.max.y) && std::isfinite(b.max.z) &&
           b.min.x <= b.max.x && b.min.y <= b.max.y && b.min.z <= b.max.z;
}

JsonValue f2_to_json(Float2 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    return a;
}

JsonValue f3_to_json(Float3 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    a.push_back(static_cast<double>(v.z));
    return a;
}

JsonValue f4_to_json(Float4 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    a.push_back(static_cast<double>(v.z));
    a.push_back(static_cast<double>(v.w));
    return a;
}

JsonValue aabb_to_json(const AABB& b) {
    JsonValue o = JsonValue::make_object();
    o.set("min", f3_to_json(b.min.to_float3()));
    o.set("max", f3_to_json(b.max.to_float3()));
    return o;
}

bool json_to_f32(const JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    out = static_cast<float>(v->number_val);
    return std::isfinite(out);
}

bool json_to_i32(const JsonValue* v, int32_t& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    const double r = std::round(v->number_val);
    if (std::abs(v->number_val - r) > 1e-6) return false;
    if (r < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        r > static_cast<double>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(r);
    return true;
}

bool json_to_u32(const JsonValue* v, uint32_t& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    const double r = std::round(v->number_val);
    if (r < 0.0 || std::abs(v->number_val - r) > 1e-6 ||
        r > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    out = static_cast<uint32_t>(r);
    return true;
}

bool json_to_f2(const JsonValue* v, Float2& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 2u) return false;
    return json_to_f32(&v->array_val[0], out.x) && json_to_f32(&v->array_val[1], out.y);
}

bool json_to_f3(const JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    return json_to_f32(&v->array_val[0], out.x) &&
           json_to_f32(&v->array_val[1], out.y) &&
           json_to_f32(&v->array_val[2], out.z);
}

bool json_to_f4(const JsonValue* v, Float4& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 4u) return false;
    return json_to_f32(&v->array_val[0], out.x) &&
           json_to_f32(&v->array_val[1], out.y) &&
           json_to_f32(&v->array_val[2], out.z) &&
           json_to_f32(&v->array_val[3], out.w);
}

bool json_to_aabb(const JsonValue* v, AABB& out) noexcept {
    if (!v || !v->is_object()) return false;
    Float3 mn{}, mx{};
    if (!json_to_f3(v->find("min"), mn) || !json_to_f3(v->find("max"), mx)) return false;
    out.min = Vec3(mn);
    out.max = Vec3(mx);
    return valid_aabb(out);
}

Status write_text_atomic(const std::filesystem::path& dst, std::string_view text) {
    if (dst.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty output file path"));
    }
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create directory for " + dst.string() + ": " + ec.message()));
        }
    }

    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp = dst;
    tmp += ".tmp." + std::to_string(core::os_pid()) + "." +
           std::to_string(tmp_seq.fetch_add(1u, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open temp file: " + tmp.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to write temp file: " + tmp.string()));
        }
    }

    Status rep = core::os_atomic_replace_file(tmp, dst);
    if (!rep) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return rep;
    }
    return {};
}

// Rebase relative file URIs when writing a cell `.stscene` into a different directory than `src_base_dir`.
void rebase_uri_if_file(std::string& uri,
                        const std::filesystem::path& src_base_dir,
                        const std::filesystem::path& dst_file_dir) {
    if (uri.empty() || src_base_dir.empty() || dst_file_dir.empty()) return;
    if (uri.starts_with("proc://") || uri.starts_with("tex://") ||
        uri.starts_with("audio://") || uri.starts_with("asset://")) {
        return;
    }
    std::string_view raw = uri;
    const bool had_file_scheme = raw.starts_with("file://");
    if (had_file_scheme) raw.remove_prefix(7);
    const std::filesystem::path orig_p(raw);
    if (orig_p.is_absolute()) return;

    std::error_code ec;
    const std::filesystem::path abs_src = std::filesystem::weakly_canonical(src_base_dir / orig_p, ec);
    if (ec) return;
    const std::filesystem::path abs_dst = std::filesystem::weakly_canonical(dst_file_dir, ec);
    if (ec) return;
    const std::filesystem::path rel = std::filesystem::relative(abs_src, abs_dst, ec);
    if (!ec && !rel.empty()) {
        std::string g = rel.generic_string();
        uri = had_file_scheme ? ("file://" + g) : g;
    } else {
        std::string g = abs_src.generic_string();
        uri = had_file_scheme ? ("file://" + g) : g;
    }
}

void rebase_entity_uris(SceneEntity& e,
                        const std::filesystem::path& src_base_dir,
                        const std::filesystem::path& dst_file_dir) {
    rebase_uri_if_file(e.mesh, src_base_dir, dst_file_dir);
    if (e.material) {
        rebase_uri_if_file(e.material->albedo_tex, src_base_dir, dst_file_dir);
        rebase_uri_if_file(e.material->normal_tex, src_base_dir, dst_file_dir);
        rebase_uri_if_file(e.material->orm_tex, src_base_dir, dst_file_dir);
        rebase_uri_if_file(e.material->emissive_tex, src_base_dir, dst_file_dir);
    }
    if (e.skeleton) rebase_uri_if_file(e.skeleton->uri, src_base_dir, dst_file_dir);
    if (e.audio) rebase_uri_if_file(e.audio->uri, src_base_dir, dst_file_dir);
    if (e.script) rebase_uri_if_file(e.script->uri, src_base_dir, dst_file_dir);
    if (e.particle_emitter) {
        rebase_uri_if_file(e.particle_emitter->texture_uri, src_base_dir, dst_file_dir);
        rebase_uri_if_file(e.particle_emitter->vfx_uri, src_base_dir, dst_file_dir);
    }
    if (e.terrain) {
        rebase_uri_if_file(e.terrain->heightmap_uri, src_base_dir, dst_file_dir);
        for (std::string& u : e.terrain->layer_albedo_uri) {
            rebase_uri_if_file(u, src_base_dir, dst_file_dir);
        }
    }
    if (e.foliage) {
        rebase_uri_if_file(e.foliage->foliage_uri, src_base_dir, dst_file_dir);
        for (SceneFoliageLayer& fl : e.foliage->layers) {
            rebase_uri_if_file(fl.mesh, src_base_dir, dst_file_dir);
            rebase_uri_if_file(fl.albedo_tex, src_base_dir, dst_file_dir);
        }
    }
}

AABB estimate_entity_world_aabb(const SceneEntity& e, Vec3 world_pos) noexcept {
    Vec3 half(std::max(0.25f, std::abs(e.scale.x) * 0.5f),
              std::max(0.25f, std::abs(e.scale.y) * 0.5f),
              std::max(0.25f, std::abs(e.scale.z) * 0.5f));
    if (e.terrain) {
        const float hx = e.terrain->world_size_x * 0.5f;
        const float hz = e.terrain->world_size_z * 0.5f;
        return AABB{
            world_pos + Vec3(-hx, 0.0f, -hz),
            world_pos + Vec3(hx, std::max(1.0f, e.terrain->height_scale), hz)
        };
    }
    if (e.physics) {
        switch (e.physics->shape) {
            case ecs::ShapeType::Box:
                half = max(half, Vec3(e.physics->half_extents));
                break;
            case ecs::ShapeType::Sphere:
                half = max(half, Vec3(e.physics->radius));
                break;
            case ecs::ShapeType::Capsule:
                half = max(half, Vec3(e.physics->radius, e.physics->half_height + e.physics->radius, e.physics->radius));
                break;
            default:
                break;
        }
    }
    return AABB{world_pos - half, world_pos + half};
}

} // namespace

GridCoord WorldPartitionGrid::world_to_cell(float wx, float wz) const noexcept {
    const float cs = (std::isfinite(cfg_.cell_size_m) && cfg_.cell_size_m >= 1e-3f) ? cfg_.cell_size_m : 64.0f;
    const float ox = std::isfinite(cfg_.origin_xz.x) ? cfg_.origin_xz.x : 0.0f;
    const float oz = std::isfinite(cfg_.origin_xz.y) ? cfg_.origin_xz.y : 0.0f;
    if (!std::isfinite(wx) || !std::isfinite(wz)) {
        return GridCoord{0, 0};
    }
    constexpr float kMaxCoord = 1000000.0f;
    const float fx = std::clamp(std::floor((wx - ox) / cs), -kMaxCoord, kMaxCoord);
    const float fz = std::clamp(std::floor((wz - oz) / cs), -kMaxCoord, kMaxCoord);
    if (!std::isfinite(fx) || !std::isfinite(fz)) {
        return GridCoord{0, 0};
    }
    return GridCoord{static_cast<int32_t>(fx), static_cast<int32_t>(fz)};
}

GridCoord WorldPartitionGrid::world_to_cell(Vec3 world_pos) const noexcept {
    return world_to_cell(world_pos.x, world_pos.z);
}

AABB WorldPartitionGrid::cell_bounds_xz(GridCoord coord, float min_y, float max_y) const noexcept {
    const float cs = (std::isfinite(cfg_.cell_size_m) && cfg_.cell_size_m >= 1e-3f) ? cfg_.cell_size_m : 64.0f;
    const float ox = std::isfinite(cfg_.origin_xz.x) ? cfg_.origin_xz.x : 0.0f;
    const float oz = std::isfinite(cfg_.origin_xz.y) ? cfg_.origin_xz.y : 0.0f;
    const float x0 = ox + static_cast<float>(coord.x) * cs;
    const float z0 = oz + static_cast<float>(coord.z) * cs;
    return AABB{
        Vec3(x0, min_y, z0),
        Vec3(x0 + cs, max_y, z0 + cs)
    };
}

Vec3 WorldPartitionGrid::cell_center_xz(GridCoord coord) const noexcept {
    const AABB b = cell_bounds_xz(coord);
    return Vec3((b.min.x + b.max.x) * 0.5f, 0.0f, (b.min.z + b.max.z) * 0.5f);
}

float WorldPartitionGrid::distance_to_cell_xz(Vec3 world_pos, GridCoord coord) const noexcept {
    if (!std::isfinite(world_pos.x) || !std::isfinite(world_pos.z)) {
        return std::numeric_limits<float>::infinity();
    }
    const AABB b = cell_bounds_xz(coord);
    const float dx = std::max({b.min.x - world_pos.x, 0.0f, world_pos.x - b.max.x});
    const float dz = std::max({b.min.z - world_pos.z, 0.0f, world_pos.z - b.max.z});
    return std::sqrt(dx * dx + dz * dz);
}

bool WorldPartitionGrid::cell_intersects_aabb_xz(GridCoord coord, const AABB& box) const noexcept {
    if (!valid_aabb(box)) return false;
    const AABB cb = cell_bounds_xz(coord);
    return (cb.min.x <= box.max.x && cb.max.x >= box.min.x) &&
           (cb.min.z <= box.max.z && cb.max.z >= box.min.z);
}

bool is_safe_partition_relative_path(std::string_view rel) noexcept {
    if (rel.empty() || rel.size() > 512u) return false;
    if (rel.front() == '/' || rel.front() == '\\') return false;
    for (char ch : rel) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 32u || c == 127u || c == '\\' || c == ':') return false;
    }
    size_t pos = 0u;
    while (pos <= rel.size()) {
        const size_t slash = rel.find('/', pos);
        const std::string_view seg = (slash == std::string_view::npos)
            ? rel.substr(pos)
            : rel.substr(pos, slash - pos);
        if (seg.empty() || seg == "." || seg == "..") {
            return false;
        }
        if (slash == std::string_view::npos) break;
        pos = slash + 1u;
    }
    return true;
}

Status validate_world_partition(const WorldPartitionManifest& m) {
    if (m.schema_version == 0u || m.schema_version > kCurrentWorldPartitionVersion) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Unsupported .stpartition schema_version {}", m.schema_version)));
    }
    if (m.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "WorldPartitionManifest name cannot be empty"));
    }
    if (!m.base_scene_path.empty() && !is_safe_partition_relative_path(m.base_scene_path)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Unsafe base_scene_path in .stpartition: " + m.base_scene_path));
    }

    const WorldGridConfig& g = m.grid;
    if (!finite_f(g.cell_size_m) || g.cell_size_m < 1.0f || g.cell_size_m > 100000.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid grid.cell_size_m (must be in [1, 100000])"));
    }
    if (!finite_f(g.load_radius_m) || g.load_radius_m < 0.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid grid.load_radius_m"));
    }
    if (!finite_f(g.unload_radius_m) || g.unload_radius_m < g.load_radius_m) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Invalid grid hysteresis: unload_radius_m must be >= load_radius_m"));
    }
    if (!finite_f(g.hlod_radius_m) || g.hlod_radius_m < 0.0f ||
        (g.hlod_radius_m > 0.0f && g.hlod_radius_m < g.unload_radius_m)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Invalid grid.hlod_radius_m (must be 0 or >= unload_radius_m)"));
    }
    if (!finite_f(g.hlod_unload_radius_m) || g.hlod_unload_radius_m < 0.0f ||
        (g.hlod_unload_radius_m > 0.0f && g.hlod_radius_m > 0.0f &&
         g.hlod_unload_radius_m < g.hlod_radius_m)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Invalid grid.hlod_unload_radius_m (must be 0 or >= hlod_radius_m)"));
    }
    if (!finite_f2(g.origin_xz)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid non-finite grid.origin_xz"));
    }
    if (g.max_commits_per_frame < 1u || g.max_commits_per_frame > 64u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid grid.max_commits_per_frame (1..64)"));
    }

    if (m.cells.size() > kMaxWorldPartitionCells) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Too many cells in .stpartition"));
    }

    std::unordered_set<GridCoord, GridCoordHash> seen_coords;
    seen_coords.reserve(m.cells.size());
    for (const WorldCellDesc& c : m.cells) {
        if (!seen_coords.insert(c.coord).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Duplicate GridCoord ({}, {}) in .stpartition", c.coord.x, c.coord.z)));
        }
        if (!is_safe_partition_relative_path(c.scene_path)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Unsafe or empty cell scene_path in .stpartition: " + c.scene_path));
        }
        if (!valid_aabb(c.world_bounds)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Invalid world_bounds on cell ({}, {})", c.coord.x, c.coord.z)));
        }
        if (c.hlod.enabled) {
            if (c.hlod.mesh_uri.empty() ||
                !finite_f3(c.hlod.center) ||
                !finite_f3(c.hlod.scale) || c.hlod.scale.x <= 0.0f || c.hlod.scale.y <= 0.0f || c.hlod.scale.z <= 0.0f ||
                !finite_f4(c.hlod.albedo) ||
                !finite_f(c.hlod.roughness) || c.hlod.roughness < 0.0f || c.hlod.roughness > 1.0f ||
                !finite_f(c.hlod.metallic) || c.hlod.metallic < 0.0f || c.hlod.metallic > 1.0f ||
                !valid_aabb(c.hlod.bounds)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Invalid HLOD proxy descriptor on cell ({}, {})", c.coord.x, c.coord.z)));
            }
            if (!c.hlod.mesh_uri.starts_with("proc://") && !c.hlod.mesh_uri.starts_with("asset://") &&
                !is_safe_partition_relative_path(c.hlod.mesh_uri)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Unsafe HLOD mesh_uri: " + c.hlod.mesh_uri));
            }
        }
    }

    for (const StreamingVolume& v : m.volumes) {
        if (v.name.empty() || !valid_aabb(v.bounds)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Invalid StreamingVolume in .stpartition: " + v.name));
        }
    }

    return {};
}

JsonValue world_partition_to_json(const WorldPartitionManifest& m) {
    JsonValue root = JsonValue::make_object();
    root.set("schema_version", static_cast<double>(m.schema_version));
    root.set("name", m.name);
    if (!m.base_scene_path.empty()) {
        root.set("base_scene_path", m.base_scene_path);
    }

    JsonValue grid = JsonValue::make_object();
    grid.set("cell_size_m", static_cast<double>(m.grid.cell_size_m));
    grid.set("load_radius_m", static_cast<double>(m.grid.load_radius_m));
    grid.set("unload_radius_m", static_cast<double>(m.grid.unload_radius_m));
    grid.set("hlod_radius_m", static_cast<double>(m.grid.hlod_radius_m));
    if (m.grid.hlod_unload_radius_m > 0.0f) {
        grid.set("hlod_unload_radius_m", static_cast<double>(m.grid.hlod_unload_radius_m));
    }
    grid.set("origin_xz", f2_to_json(m.grid.origin_xz));
    grid.set("max_commits_per_frame", static_cast<double>(m.grid.max_commits_per_frame));
    root.set("grid", std::move(grid));

    JsonValue cells = JsonValue::make_array();
    for (const WorldCellDesc& c : m.cells) {
        JsonValue cj = JsonValue::make_object();
        JsonValue coord = JsonValue::make_array();
        coord.push_back(static_cast<double>(c.coord.x));
        coord.push_back(static_cast<double>(c.coord.z));
        cj.set("coord", std::move(coord));
        cj.set("scene_path", c.scene_path);
        cj.set("world_bounds", aabb_to_json(c.world_bounds));
        cj.set("entity_count", static_cast<double>(c.entity_count));
        cj.set("always_loaded", c.always_loaded);

        JsonValue hj = JsonValue::make_object();
        hj.set("enabled", c.hlod.enabled);
        hj.set("mesh_uri", c.hlod.mesh_uri);
        hj.set("center", f3_to_json(c.hlod.center));
        hj.set("scale", f3_to_json(c.hlod.scale));
        hj.set("albedo", f4_to_json(c.hlod.albedo));
        hj.set("roughness", static_cast<double>(c.hlod.roughness));
        hj.set("metallic", static_cast<double>(c.hlod.metallic));
        hj.set("bounds", aabb_to_json(c.hlod.bounds));
        cj.set("hlod", std::move(hj));

        cells.push_back(std::move(cj));
    }
    root.set("cells", std::move(cells));

    JsonValue vols = JsonValue::make_array();
    for (const StreamingVolume& v : m.volumes) {
        JsonValue vj = JsonValue::make_object();
        vj.set("name", v.name);
        vj.set("bounds", aabb_to_json(v.bounds));
        vj.set("always_loaded", v.always_loaded);
        vj.set("enabled", v.enabled);
        vj.set("priority", static_cast<double>(v.priority));
        vols.push_back(std::move(vj));
    }
    root.set("volumes", std::move(vols));
    return root;
}

Result<WorldPartitionManifest> world_partition_from_json(const JsonValue& root) {
    if (!root.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, ".stpartition root must be a JSON object"));
    }

    WorldPartitionManifest m{};
    if (!json_to_u32(root.find("schema_version"), m.schema_version)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing or invalid .stpartition schema_version"));
    }
    if (const auto* nv = root.find("name"); !nv || !nv->is_string()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing or invalid .stpartition name"));
    } else {
        m.name = nv->string_val;
    }
    if (const auto* bv = root.find("base_scene_path")) {
        if (!bv->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition base_scene_path"));
        }
        m.base_scene_path = bv->string_val;
    }

    const auto* gv = root.find("grid");
    if (!gv || !gv->is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing .stpartition grid object"));
    }
    if (!json_to_f32(gv->find("cell_size_m"), m.grid.cell_size_m) ||
        !json_to_f32(gv->find("load_radius_m"), m.grid.load_radius_m) ||
        !json_to_f32(gv->find("unload_radius_m"), m.grid.unload_radius_m) ||
        !json_to_f32(gv->find("hlod_radius_m"), m.grid.hlod_radius_m)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing or invalid .stpartition grid radii/cell_size"));
    }
    if (const auto* huv = gv->find("hlod_unload_radius_m")) {
        if (!json_to_f32(huv, m.grid.hlod_unload_radius_m)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition grid.hlod_unload_radius_m"));
        }
    }
    if (const auto* ov = gv->find("origin_xz")) {
        if (!json_to_f2(ov, m.grid.origin_xz)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition grid.origin_xz"));
        }
    }
    if (const auto* mv = gv->find("max_commits_per_frame")) {
        if (!json_to_u32(mv, m.grid.max_commits_per_frame)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition grid.max_commits_per_frame"));
        }
    }

    const auto* cv = root.find("cells");
    if (!cv || !cv->is_array()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing or invalid .stpartition cells array"));
    }
    if (cv->array_val.size() > kMaxWorldPartitionCells) {
        return std::unexpected(make_error(ErrorCode::ValidationError, ".stpartition exceeds max cell limit"));
    }
    m.cells.reserve(cv->array_val.size());

    for (const JsonValue& cj : cv->array_val) {
        if (!cj.is_object()) {
            return std::unexpected(make_error(ErrorCode::ParseError, ".stpartition cell entry must be an object"));
        }
        WorldCellDesc cell{};
        const auto* coord_v = cj.find("coord");
        if (!coord_v || !coord_v->is_array() || coord_v->array_val.size() != 2u ||
            !json_to_i32(&coord_v->array_val[0], cell.coord.x) ||
            !json_to_i32(&coord_v->array_val[1], cell.coord.z)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition cell.coord"));
        }
        const auto* sp_v = cj.find("scene_path");
        if (!sp_v || !sp_v->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Missing .stpartition cell.scene_path"));
        }
        cell.scene_path = sp_v->string_val;
        if (!json_to_aabb(cj.find("world_bounds"), cell.world_bounds)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition cell.world_bounds"));
        }
        if (const auto* ec_v = cj.find("entity_count")) {
            if (!json_to_u32(ec_v, cell.entity_count)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition cell.entity_count"));
            }
        }
        if (const auto* al_v = cj.find("always_loaded")) {
            if (!al_v->is_bool()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition cell.always_loaded"));
            }
            cell.always_loaded = al_v->bool_val;
        }
        if (const auto* hv = cj.find("hlod")) {
            if (!hv->is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition cell.hlod"));
            }
            if (const auto* en = hv->find("enabled")) {
                if (!en->is_bool()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid hlod.enabled"));
                cell.hlod.enabled = en->bool_val;
            }
            if (const auto* mu = hv->find("mesh_uri")) {
                if (!mu->is_string()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid hlod.mesh_uri"));
                cell.hlod.mesh_uri = mu->string_val;
            }
            if (cell.hlod.enabled) {
                if (!json_to_f3(hv->find("center"), cell.hlod.center) ||
                    !json_to_f3(hv->find("scale"), cell.hlod.scale) ||
                    !json_to_f4(hv->find("albedo"), cell.hlod.albedo) ||
                    !json_to_f32(hv->find("roughness"), cell.hlod.roughness) ||
                    !json_to_f32(hv->find("metallic"), cell.hlod.metallic) ||
                    !json_to_aabb(hv->find("bounds"), cell.hlod.bounds)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition cell.hlod properties"));
                }
            }
        } else {
            cell.hlod.enabled = false;
        }
        m.cells.push_back(std::move(cell));
    }

    if (const auto* vv = root.find("volumes")) {
        if (!vv->is_array()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition volumes array"));
        }
        m.volumes.reserve(vv->array_val.size());
        for (const JsonValue& vj : vv->array_val) {
            if (!vj.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition volume entry"));
            }
            StreamingVolume vol{};
            const auto* vn = vj.find("name");
            if (!vn || !vn->is_string()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Missing volume.name"));
            }
            vol.name = vn->string_val;
            if (!json_to_aabb(vj.find("bounds"), vol.bounds)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid volume.bounds"));
            }
            if (const auto* al = vj.find("always_loaded")) {
                if (!al->is_bool()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid volume.always_loaded"));
                vol.always_loaded = al->bool_val;
            }
            if (const auto* en = vj.find("enabled")) {
                if (!en->is_bool()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid volume.enabled"));
                vol.enabled = en->bool_val;
            }
            if (const auto* pr = vj.find("priority")) {
                if (!json_to_i32(pr, vol.priority)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid volume.priority"));
            }
            m.volumes.push_back(std::move(vol));
        }
    }

    if (auto vst = validate_world_partition(m); !vst) {
        return std::unexpected(vst.error());
    }
    return m;
}

Status save_world_partition(const std::filesystem::path& path,
                            const WorldPartitionManifest& manifest) {
    if (auto vst = validate_world_partition(manifest); !vst) {
        return vst;
    }
    const std::string text = dump_json(world_partition_to_json(manifest), 2) + "\n";
    return write_text_atomic(path, text);
}

Result<WorldPartitionManifest> load_world_partition(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to open .stpartition: " + path.string()));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || sz > 64LL * 1024LL * 1024LL) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpartition file size"));
    }
    ifs.seekg(0, std::ios::beg);
    std::string raw(static_cast<size_t>(sz), '\0');
    if (!ifs.read(raw.data(), sz)) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to read .stpartition: " + path.string()));
    }
    auto jres = parse_json(raw);
    if (!jres) {
        return std::unexpected(jres.error());
    }
    return world_partition_from_json(*jres);
}

Result<PartitionResult> partition_scene_to_grid(
    const SceneDocument& doc,
    const std::filesystem::path& src_base_dir,
    const std::filesystem::path& out_dir,
    const PartitionOptions& options) {
    if (out_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "partition_scene_to_grid requires non-empty out_dir"));
    }
    if (!is_safe_partition_relative_path(options.manifest_filename) ||
        !is_safe_partition_relative_path(options.base_scene_filename) ||
        !is_safe_partition_relative_path(options.cells_subdir)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unsafe filename or subdir in PartitionOptions"));
    }

    SceneDocument working = doc;
    if (auto mst = migrate_scene_document(working); !mst) {
        return std::unexpected(mst.error());
    }
    ensure_scene_entity_ids(working);
    if (auto vst = validate_scene(working); !vst) {
        return std::unexpected(vst.error());
    }

    // Expand prefabs cleanly so partitioned cells are self-contained and deterministic
    auto expanded_res = resolve_scene_prefabs(working, src_base_dir, nullptr);
    if (!expanded_res) {
        return std::unexpected(expanded_res.error());
    }
    SceneDocument expanded = std::move(expanded_res->expanded_doc);

    WorldPartitionManifest manifest{};
    manifest.schema_version = kCurrentWorldPartitionVersion;
    manifest.name = expanded.name.empty() ? std::string("PartitionedWorld") : expanded.name;
    manifest.base_scene_path = options.base_scene_filename;
    manifest.grid = options.grid;
    manifest.volumes = options.volumes;

    // Validate grid config & volumes early before touching disk
    if (auto vst = validate_world_partition(manifest); !vst) {
        return std::unexpected(vst.error());
    }

    const WorldPartitionGrid grid(options.grid);

    // Index entities by name for parent-chain resolution & world position computation
    std::unordered_map<std::string, size_t> by_name;
    by_name.reserve(expanded.entities.size());
    for (size_t i = 0u; i < expanded.entities.size(); ++i) {
        by_name.emplace(expanded.entities[i].name, i);
    }

    auto root_index_of = [&](size_t idx) -> size_t {
        size_t cur = idx;
        size_t hops = 0u;
        while (!expanded.entities[cur].parent.empty() && hops <= expanded.entities.size()) {
            auto it = by_name.find(expanded.entities[cur].parent);
            if (it == by_name.end()) break;
            cur = it->second;
            ++hops;
        }
        return cur;
    };

    auto approx_world_pos = [&](size_t idx) -> Vec3 {
        Vec3 acc = Vec3::zero();
        size_t cur = idx;
        size_t hops = 0u;
        while (hops <= expanded.entities.size()) {
            acc += Vec3(expanded.entities[cur].pos);
            if (expanded.entities[cur].parent.empty()) break;
            auto it = by_name.find(expanded.entities[cur].parent);
            if (it == by_name.end()) break;
            cur = it->second;
            ++hops;
        }
        return acc;
    };

    // Determine which root entities belong in base_scene (always-resident: explicitly requested,
    // infinite planes, or large multi-cell terrains) vs spatial grid cells.
    std::unordered_set<size_t> base_roots;
    for (size_t i = 0u; i < expanded.entities.size(); ++i) {
        const size_t r = root_index_of(i);
        const SceneEntity& e = expanded.entities[i];
        const bool explicit_res = options.always_resident_entities.contains(e.name) ||
                                  options.always_resident_entities.contains(expanded.entities[r].name);
        const bool is_plane = e.physics && e.physics->shape == ecs::ShapeType::Plane;
        const bool is_huge_terrain = e.terrain &&
                                     (e.terrain->world_size_x > options.grid.cell_size_m * 1.5f ||
                                      e.terrain->world_size_z > options.grid.cell_size_m * 1.5f);
        if (explicit_res || is_plane || is_huge_terrain) {
            base_roots.insert(r);
        }
    }

    SceneDocument base_doc{};
    base_doc.schema_version = kCurrentSceneSchemaVersion;
    base_doc.name = manifest.name + "_Base";
    base_doc.settings = expanded.settings;
    base_doc.cameras = expanded.cameras;
    base_doc.lights = expanded.lights;

    struct CellBucket {
        std::vector<SceneEntity> entities;
        AABB content_bounds = AABB::empty();
        Vec3 albedo_sum = Vec3::zero();
        float rough_sum = 0.0f;
        float metal_sum = 0.0f;
        uint32_t mat_count = 0u;
    };
    std::map<GridCoord, CellBucket> buckets;

    uint32_t total_partitioned = 0u;
    const std::filesystem::path cells_dir = out_dir / options.cells_subdir;

    for (size_t i = 0u; i < expanded.entities.size(); ++i) {
        const size_t r = root_index_of(i);
        SceneEntity copy = expanded.entities[i];
        if (base_roots.contains(r)) {
            rebase_entity_uris(copy, src_base_dir, out_dir);
            base_doc.entities.push_back(std::move(copy));
            continue;
        }

        const Vec3 root_wp = approx_world_pos(r);
        const Vec3 ent_wp = approx_world_pos(i);
        const GridCoord coord = grid.world_to_cell(root_wp);
        CellBucket& bucket = buckets[coord];
        const AABB ea = estimate_entity_world_aabb(copy, ent_wp);
        bucket.content_bounds.merge(ea);
        if (copy.material) {
            bucket.albedo_sum += Vec3(copy.material->albedo.x, copy.material->albedo.y, copy.material->albedo.z);
            bucket.rough_sum += copy.material->roughness;
            bucket.metal_sum += copy.material->metallic;
            ++bucket.mat_count;
        }
        rebase_entity_uris(copy, src_base_dir, cells_dir);
        bucket.entities.push_back(std::move(copy));
        ++total_partitioned;
    }

    std::error_code dir_ec;
    std::filesystem::create_directories(cells_dir, dir_ec);
    if (dir_ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed to create partition output directories: " + dir_ec.message()));
    }

    const std::filesystem::path base_path = out_dir / options.base_scene_filename;
    if (auto st = save_stscene(base_path, base_doc); !st) {
        return std::unexpected(st.error());
    }

    manifest.cells.reserve(buckets.size());
    for (auto& [coord, bucket] : buckets) {
        const std::string cell_file = std::format("cell_{}_{}.stscene", coord.x, coord.z);
        const std::string rel_path = options.cells_subdir + "/" + cell_file;

        SceneDocument cell_doc{};
        cell_doc.schema_version = kCurrentSceneSchemaVersion;
        cell_doc.name = std::format("{}_Cell_{}_{}", manifest.name, coord.x, coord.z);
        cell_doc.settings = expanded.settings;
        cell_doc.entities = std::move(bucket.entities);

        if (auto st = save_stscene(out_dir / rel_path, cell_doc); !st) {
            return std::unexpected(st.error());
        }

        AABB wb = grid.cell_bounds_xz(coord, 0.0f, 1.0f);
        if (!bucket.content_bounds.is_empty()) {
            wb.min.y = bucket.content_bounds.min.y;
            wb.max.y = std::max(bucket.content_bounds.max.y, wb.min.y + 0.5f);
        }

        WorldCellDesc cdesc{};
        cdesc.coord = coord;
        cdesc.scene_path = rel_path;
        cdesc.world_bounds = wb;
        cdesc.entity_count = static_cast<uint32_t>(cell_doc.entities.size());
        cdesc.always_loaded = false;

        if (options.generate_hlod && !bucket.content_bounds.is_empty()) {
            const Vec3 ext = bucket.content_bounds.max - bucket.content_bounds.min;
            const Vec3 ctr = (bucket.content_bounds.min + bucket.content_bounds.max) * 0.5f;
            cdesc.hlod.enabled = true;
            cdesc.hlod.mesh_uri = options.hlod_mesh_uri.empty() ? std::string("proc://cube") : options.hlod_mesh_uri;
            cdesc.hlod.center = ctr.to_float3();
            cdesc.hlod.scale = Float3{
                std::max(0.5f, ext.x),
                std::max(0.5f, ext.y),
                std::max(0.5f, ext.z)
            };
            if (bucket.mat_count > 0u) {
                const float inv = 1.0f / static_cast<float>(bucket.mat_count);
                cdesc.hlod.albedo = Float4{
                    std::clamp(bucket.albedo_sum.x * inv, 0.0f, 1.0f),
                    std::clamp(bucket.albedo_sum.y * inv, 0.0f, 1.0f),
                    std::clamp(bucket.albedo_sum.z * inv, 0.0f, 1.0f),
                    1.0f
                };
                cdesc.hlod.roughness = std::clamp(bucket.rough_sum * inv, 0.05f, 1.0f);
                cdesc.hlod.metallic = std::clamp(bucket.metal_sum * inv, 0.0f, 1.0f);
            }
            cdesc.hlod.bounds = bucket.content_bounds;
        } else {
            cdesc.hlod.enabled = false;
        }

        manifest.cells.push_back(std::move(cdesc));
    }

    const std::filesystem::path manifest_path = out_dir / options.manifest_filename;
    if (auto st = save_world_partition(manifest_path, manifest); !st) {
        return std::unexpected(st.error());
    }

    PartitionResult res{};
    res.manifest_path = manifest_path;
    res.base_scene_path = base_path;
    res.total_entities_partitioned = total_partitioned;
    res.base_entities_count = static_cast<uint32_t>(base_doc.entities.size());
    res.cell_count = static_cast<uint32_t>(manifest.cells.size());
    res.manifest = std::move(manifest);
    return res;
}

} // namespace stratum::scene
