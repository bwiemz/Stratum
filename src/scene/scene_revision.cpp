#include "stratum/scene/scene_revision.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <signal.h>
    #include <sys/types.h>
    #include <unistd.h>
#endif

namespace stratum::scene {

namespace {

constexpr size_t kInprocMutexStripes = 64u;
std::array<std::timed_mutex, kInprocMutexStripes>& lock_mutex_table() {
    static std::array<std::timed_mutex, kInprocMutexStripes> table;
    return table;
}

std::timed_mutex& mutex_for_path(const std::filesystem::path& path) {
    std::error_code ec;
    const std::filesystem::path norm = std::filesystem::weakly_canonical(path, ec);
    const std::string key = (ec ? path.lexically_normal() : norm).generic_string();
    const uint64_t h = fnv1a_64(key);
    return lock_mutex_table()[static_cast<size_t>(h % kInprocMutexStripes)];
}

int64_t unix_epoch_ms() noexcept {
    const auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
}

struct TempFileGuard {
    std::filesystem::path path;
    bool armed = true;

    explicit TempFileGuard(std::filesystem::path p) : path(std::move(p)) {}
    ~TempFileGuard() noexcept {
        if (armed && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;

    void release() noexcept { armed = false; }
};

bool is_process_definitely_dead(uint64_t pid) noexcept {
    if (pid == 0u || pid == core::os_pid()) {
        return false;
    }
#if defined(_WIN32)
    if (pid > static_cast<uint64_t>(std::numeric_limits<DWORD>::max())) {
        return true;
    }
    HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        const DWORD err = ::GetLastError();
        return err == ERROR_INVALID_PARAMETER;
    }
    DWORD exit_code = 0;
    const BOOL ok = ::GetExitCodeProcess(h, &exit_code);
    ::CloseHandle(h);
    return ok != FALSE && exit_code != STILL_ACTIVE;
#else
    if (pid > static_cast<uint64_t>(std::numeric_limits<pid_t>::max())) {
        return true;
    }
    if (::kill(static_cast<pid_t>(pid), 0) == -1) {
        return errno == ESRCH;
    }
    return false;
#endif
}

struct LockFileInfo {
    uint64_t pid = 0u;
    int64_t time_ms = 0;
    bool has_pid = false;
    bool has_time = false;
};

LockFileInfo read_lock_file_info(const std::filesystem::path& lock_path) {
    LockFileInfo info{};
    std::ifstream ifs(lock_path, std::ios::binary);
    if (!ifs.is_open()) {
        return info;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        if (line.starts_with("pid=")) {
            const std::string_view sv(line.data() + 4, line.size() - 4);
            uint64_t parsed_pid = 0u;
            const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed_pid);
            if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
                info.pid = parsed_pid;
                info.has_pid = true;
            }
        } else if (line.starts_with("time_ms=")) {
            const std::string_view sv(line.data() + 8, line.size() - 8);
            int64_t parsed_time = 0;
            const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed_time);
            if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
                info.time_ms = parsed_time;
                info.has_time = true;
            }
        }
    }
    return info;
}

bool is_lock_file_stale(const std::filesystem::path& lock_path, uint32_t stale_age_ms) {
    std::error_code ec;
    if (!std::filesystem::exists(lock_path, ec) || ec) {
        return false;
    }

    const LockFileInfo info = read_lock_file_info(lock_path);
    if (info.has_pid && is_process_definitely_dead(info.pid)) {
        return true;
    }

    const int64_t now_ms = unix_epoch_ms();
    if (info.has_time && now_ms > info.time_ms &&
        static_cast<uint64_t>(now_ms - info.time_ms) >= static_cast<uint64_t>(stale_age_ms)) {
        return true;
    }

    // Fallback to file mtime age (handles corrupt/empty stale lock files safely after grace window)
    const auto mtime = std::filesystem::last_write_time(lock_path, ec);
    if (!ec) {
        const auto now_ft = std::filesystem::file_time_type::clock::now();
        if (now_ft > mtime) {
            const auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now_ft - mtime).count();
            const int64_t threshold_ms = std::max<int64_t>(200, static_cast<int64_t>(stale_age_ms));
            if (age_ms >= threshold_ms) {
                return true;
            }
        }
    }
    return false;
}

void try_break_stale_lock(const std::filesystem::path& lock_path) noexcept {
    static std::atomic<uint64_t> s_stale_seq{0u};
    const uint64_t seq = s_stale_seq.fetch_add(1u, std::memory_order_relaxed);
    std::filesystem::path reclaimed = lock_path;
    reclaimed += std::format(".stale.{}.{}", core::os_pid(), seq);

    std::error_code ec;
    std::filesystem::rename(lock_path, reclaimed, ec);
    if (!ec) {
        std::filesystem::remove(reclaimed, ec);
    }
}

enum class CreateLockStatus : uint8_t {
    Created = 0,
    AlreadyExists = 1,
    Failed = 2
};

CreateLockStatus try_create_lock_file_exclusive(const std::filesystem::path& lock_path,
                                                const std::string& payload,
                                                std::string& out_error) {
#if defined(_WIN32)
    const std::wstring wpath = lock_path.wstring();
    HANDLE h = ::CreateFileW(
        wpath.c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ,
        nullptr,
        CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) {
            return CreateLockStatus::AlreadyExists;
        }
        out_error = "CreateFileW failed for lock '" + lock_path.string() + "' (Win32 error " +
                    std::to_string(static_cast<unsigned long>(err)) + ")";
        return CreateLockStatus::Failed;
    }
    DWORD written = 0;
    const BOOL ok = ::WriteFile(h, payload.data(), static_cast<DWORD>(payload.size()), &written, nullptr);
    ::CloseHandle(h);
    if (!ok || written != static_cast<DWORD>(payload.size())) {
        std::error_code ec;
        std::filesystem::remove(lock_path, ec);
        out_error = "Failed writing lock file payload: " + lock_path.string();
        return CreateLockStatus::Failed;
    }
    return CreateLockStatus::Created;
#else
    const int fd = ::open(lock_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
    if (fd < 0) {
        const int err = errno;
        if (err == EEXIST) {
            return CreateLockStatus::AlreadyExists;
        }
        out_error = "open(O_CREAT|O_EXCL) failed for lock '" + lock_path.string() + "': " +
                    std::error_code(err, std::generic_category()).message();
        return CreateLockStatus::Failed;
    }
    size_t total = 0u;
    while (total < payload.size()) {
        const ssize_t n = ::write(fd, payload.data() + total, payload.size() - total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            const int err = errno;
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(lock_path, ec);
            out_error = "write() failed for lock '" + lock_path.string() + "': " +
                        std::error_code(err, std::generic_category()).message();
            return CreateLockStatus::Failed;
        }
        total += static_cast<size_t>(n);
    }
    ::close(fd);
    return CreateLockStatus::Created;
#endif
}

// ============================================================================
// Formatting Helpers for Structured Conflict Values
// ============================================================================

std::string fmt_f(float v) {
    if (std::abs(v) < 1e-6f) {
        v = 0.0f;
    }
    return std::format("{:.6g}", v);
}

std::string fmt_f2(const Float2& v) {
    return std::format("[{}, {}]", fmt_f(v.x), fmt_f(v.y));
}

std::string fmt_f3(const Float3& v) {
    return std::format("[{}, {}, {}]", fmt_f(v.x), fmt_f(v.y), fmt_f(v.z));
}

std::string fmt_f4(const Float4& v) {
    return std::format("[{}, {}, {}, {}]", fmt_f(v.x), fmt_f(v.y), fmt_f(v.z), fmt_f(v.w));
}

std::string fmt_bool(bool b) {
    return b ? "true" : "false";
}

std::string fmt_str(const std::string& s) {
    return s;
}

std::string fmt_u8(uint8_t v) {
    return std::to_string(static_cast<unsigned>(v));
}

std::string fmt_u32(uint32_t v) {
    return std::to_string(v);
}

std::string fmt_body_type(ecs::BodyType b) {
    switch (b) {
        case ecs::BodyType::Static: return "static";
        case ecs::BodyType::Dynamic: return "dynamic";
        case ecs::BodyType::Kinematic: return "kinematic";
    }
    return "unknown";
}

std::string fmt_shape_type(ecs::ShapeType s) {
    switch (s) {
        case ecs::ShapeType::Box: return "box";
        case ecs::ShapeType::Sphere: return "sphere";
        case ecs::ShapeType::Capsule: return "capsule";
        case ecs::ShapeType::Plane: return "plane";
        case ecs::ShapeType::Heightfield: return "heightfield";
    }
    return "unknown";
}

template <typename T, typename FmtFn>
void merge_field_3way(const T& base,
                      const T& local,
                      const T& remote,
                      T& out,
                      std::string_view owner_name,
                      std::string_view field_name,
                      FmtFn&& fmt_fn,
                      std::vector<SceneMergeConflict>& conflicts) {
    if (local == remote) {
        out = local;
        return;
    }
    if (local == base) {
        out = remote;
        return;
    }
    if (remote == base) {
        out = local;
        return;
    }
    out = local;
    conflicts.push_back(SceneMergeConflict{
        std::string(owner_name),
        std::string(field_name),
        fmt_fn(base),
        fmt_fn(local),
        fmt_fn(remote)
    });
}

template <typename T>
void merge_optional_component_3way(const std::optional<T>& base,
                                   const std::optional<T>& local,
                                   const std::optional<T>& remote,
                                   std::optional<T>& out,
                                   std::string_view owner_name,
                                   std::string_view field_name,
                                   std::vector<SceneMergeConflict>& conflicts) {
    auto presence = [](const std::optional<T>& opt) -> std::string {
        return opt.has_value() ? "<set>" : "<absent>";
    };
    merge_field_3way(base, local, remote, out, owner_name, field_name, presence, conflicts);
}

void merge_settings_3way(const SceneSettings& b,
                         const SceneSettings& l,
                         const SceneSettings& r,
                         SceneSettings& out,
                         std::vector<SceneMergeConflict>& conflicts) {
    constexpr std::string_view kOwner = "<settings>";
    merge_field_3way(b.gravity, l.gravity, r.gravity, out.gravity, kOwner, "gravity", fmt_f3, conflicts);
    merge_field_3way(b.ambient, l.ambient, r.ambient, out.ambient, kOwner, "ambient", fmt_f3, conflicts);
    merge_field_3way(b.sky_hdr, l.sky_hdr, r.sky_hdr, out.sky_hdr, kOwner, "sky_hdr", fmt_str, conflicts);
    merge_field_3way(b.ibl_intensity, l.ibl_intensity, r.ibl_intensity, out.ibl_intensity, kOwner, "ibl_intensity", fmt_f, conflicts);
    merge_field_3way(b.fog_density, l.fog_density, r.fog_density, out.fog_density, kOwner, "fog_density", fmt_f, conflicts);
    merge_field_3way(b.fog_height_falloff, l.fog_height_falloff, r.fog_height_falloff, out.fog_height_falloff, kOwner, "fog_height_falloff", fmt_f, conflicts);
    merge_field_3way(b.fog_start, l.fog_start, r.fog_start, out.fog_start, kOwner, "fog_start", fmt_f, conflicts);
    merge_field_3way(b.fog_color, l.fog_color, r.fog_color, out.fog_color, kOwner, "fog_color", fmt_f3, conflicts);
    merge_field_3way(b.intro_sequence, l.intro_sequence, r.intro_sequence, out.intro_sequence, kOwner, "intro_sequence", fmt_str, conflicts);
}

void merge_camera_3way(const SceneCamera& b,
                       const SceneCamera& l,
                       const SceneCamera& r,
                       SceneCamera& out,
                       std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    const std::string owner = "camera:" + b.name;
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.look_at, l.look_at, r.look_at, out.look_at, owner, "look_at", fmt_f3, conflicts);
    merge_field_3way(b.fov, l.fov, r.fov, out.fov, owner, "fov", fmt_f, conflicts);
    merge_field_3way(b.near_z, l.near_z, r.near_z, out.near_z, owner, "near_z", fmt_f, conflicts);
    merge_field_3way(b.far_z, l.far_z, r.far_z, out.far_z, owner, "far_z", fmt_f, conflicts);
    merge_field_3way(b.primary, l.primary, r.primary, out.primary, owner, "primary", fmt_bool, conflicts);
}

void merge_light_3way(const SceneLight& b,
                      const SceneLight& l,
                      const SceneLight& r,
                      SceneLight& out,
                      std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    const std::string owner = "light:" + b.name;
    merge_field_3way(b.type, l.type, r.type, out.type, owner, "type", fmt_str, conflicts);
    merge_field_3way(b.dir, l.dir, r.dir, out.dir, owner, "dir", fmt_f3, conflicts);
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.color, l.color, r.color, out.color, owner, "color", fmt_f3, conflicts);
    merge_field_3way(b.intensity, l.intensity, r.intensity, out.intensity, owner, "intensity", fmt_f, conflicts);
    merge_field_3way(b.range, l.range, r.range, out.range, owner, "range", fmt_f, conflicts);
    merge_field_3way(b.inner_cone_deg, l.inner_cone_deg, r.inner_cone_deg, out.inner_cone_deg, owner, "inner_cone_deg", fmt_f, conflicts);
    merge_field_3way(b.outer_cone_deg, l.outer_cone_deg, r.outer_cone_deg, out.outer_cone_deg, owner, "outer_cone_deg", fmt_f, conflicts);
    merge_field_3way(b.size, l.size, r.size, out.size, owner, "size", fmt_f2, conflicts);
    merge_field_3way(b.right, l.right, r.right, out.right, owner, "right", fmt_f3, conflicts);
    merge_field_3way(b.up, l.up, r.up, out.up, owner, "up", fmt_f3, conflicts);
    merge_field_3way(b.cast_shadows, l.cast_shadows, r.cast_shadows, out.cast_shadows, owner, "cast_shadows", fmt_bool, conflicts);
}

void merge_material_3way(const SceneMaterial& b,
                         const SceneMaterial& l,
                         const SceneMaterial& r,
                         SceneMaterial& out,
                         std::string_view entity_name,
                         std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.albedo, l.albedo, r.albedo, out.albedo, entity_name, "material.albedo", fmt_f4, conflicts);
    merge_field_3way(b.roughness, l.roughness, r.roughness, out.roughness, entity_name, "material.roughness", fmt_f, conflicts);
    merge_field_3way(b.metallic, l.metallic, r.metallic, out.metallic, entity_name, "material.metallic", fmt_f, conflicts);
    merge_field_3way(b.emissive, l.emissive, r.emissive, out.emissive, entity_name, "material.emissive", fmt_f, conflicts);
    merge_field_3way(b.flags, l.flags, r.flags, out.flags, entity_name, "material.flags", fmt_u32, conflicts);
    merge_field_3way(b.albedo_tex, l.albedo_tex, r.albedo_tex, out.albedo_tex, entity_name, "material.albedo_tex", fmt_str, conflicts);
    merge_field_3way(b.normal_tex, l.normal_tex, r.normal_tex, out.normal_tex, entity_name, "material.normal_tex", fmt_str, conflicts);
    merge_field_3way(b.orm_tex, l.orm_tex, r.orm_tex, out.orm_tex, entity_name, "material.orm_tex", fmt_str, conflicts);
    merge_field_3way(b.emissive_tex, l.emissive_tex, r.emissive_tex, out.emissive_tex, entity_name, "material.emissive_tex", fmt_str, conflicts);
    merge_field_3way(b.virtual_tex, l.virtual_tex, r.virtual_tex, out.virtual_tex, entity_name, "material.virtual_tex", fmt_str, conflicts);
    merge_field_3way(b.clearcoat, l.clearcoat, r.clearcoat, out.clearcoat, entity_name, "material.clearcoat", fmt_f, conflicts);
    merge_field_3way(b.clearcoat_roughness, l.clearcoat_roughness, r.clearcoat_roughness, out.clearcoat_roughness, entity_name, "material.clearcoat_roughness", fmt_f, conflicts);
    merge_field_3way(b.sheen, l.sheen, r.sheen, out.sheen, entity_name, "material.sheen", fmt_f, conflicts);
    merge_field_3way(b.sheen_color, l.sheen_color, r.sheen_color, out.sheen_color, entity_name, "material.sheen_color", fmt_f3, conflicts);
    merge_field_3way(b.subsurface, l.subsurface, r.subsurface, out.subsurface, entity_name, "material.subsurface", fmt_f, conflicts);
    merge_field_3way(b.subsurface_color, l.subsurface_color, r.subsurface_color, out.subsurface_color, entity_name, "material.subsurface_color", fmt_f3, conflicts);
    merge_field_3way(b.alpha_mode, l.alpha_mode, r.alpha_mode, out.alpha_mode, entity_name, "material.alpha_mode", fmt_u8, conflicts);
    merge_field_3way(b.alpha_cutoff, l.alpha_cutoff, r.alpha_cutoff, out.alpha_cutoff, entity_name, "material.alpha_cutoff", fmt_f, conflicts);
}

void merge_physics_3way(const ScenePhysics& b,
                        const ScenePhysics& l,
                        const ScenePhysics& r,
                        ScenePhysics& out,
                        std::string_view entity_name,
                        std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.body, l.body, r.body, out.body, entity_name, "physics.body", fmt_body_type, conflicts);
    merge_field_3way(b.mass, l.mass, r.mass, out.mass, entity_name, "physics.mass", fmt_f, conflicts);
    merge_field_3way(b.restitution, l.restitution, r.restitution, out.restitution, entity_name, "physics.restitution", fmt_f, conflicts);
    merge_field_3way(b.friction, l.friction, r.friction, out.friction, entity_name, "physics.friction", fmt_f, conflicts);
    merge_field_3way(b.linear_damping, l.linear_damping, r.linear_damping, out.linear_damping, entity_name, "physics.linear_damping", fmt_f, conflicts);
    merge_field_3way(b.angular_damping, l.angular_damping, r.angular_damping, out.angular_damping, entity_name, "physics.angular_damping", fmt_f, conflicts);
    merge_field_3way(b.shape, l.shape, r.shape, out.shape, entity_name, "physics.shape", fmt_shape_type, conflicts);
    merge_field_3way(b.half_extents, l.half_extents, r.half_extents, out.half_extents, entity_name, "physics.half_extents", fmt_f3, conflicts);
    merge_field_3way(b.radius, l.radius, r.radius, out.radius, entity_name, "physics.radius", fmt_f, conflicts);
    merge_field_3way(b.half_height, l.half_height, r.half_height, out.half_height, entity_name, "physics.half_height", fmt_f, conflicts);
    merge_field_3way(b.plane_normal, l.plane_normal, r.plane_normal, out.plane_normal, entity_name, "physics.plane_normal", fmt_f3, conflicts);
    merge_field_3way(b.plane_offset, l.plane_offset, r.plane_offset, out.plane_offset, entity_name, "physics.plane_offset", fmt_f, conflicts);
    merge_field_3way(b.collision_layer, l.collision_layer, r.collision_layer, out.collision_layer, entity_name, "physics.collision_layer", fmt_u32, conflicts);
    merge_field_3way(b.collision_mask, l.collision_mask, r.collision_mask, out.collision_mask, entity_name, "physics.collision_mask", fmt_u32, conflicts);
    merge_field_3way(b.is_trigger, l.is_trigger, r.is_trigger, out.is_trigger, entity_name, "physics.is_trigger", fmt_bool, conflicts);
    merge_field_3way(b.enable_ccd, l.enable_ccd, r.enable_ccd, out.enable_ccd, entity_name, "physics.enable_ccd", fmt_bool, conflicts);
}

void merge_script_3way(const SceneScript& b,
                       const SceneScript& l,
                       const SceneScript& r,
                       SceneScript& out,
                       std::string_view entity_name,
                       std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.uri, l.uri, r.uri, out.uri, entity_name, "script.uri", fmt_str, conflicts);
    merge_field_3way(b.kind, l.kind, r.kind, out.kind, entity_name, "script.kind", fmt_str, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "script.enabled", fmt_bool, conflicts);
}

void merge_entity_3way(const SceneEntity& b,
                       const SceneEntity& l,
                       const SceneEntity& r,
                       SceneEntity& out,
                       std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    // Preserve stable EntityId if present
    if (l.id == r.id) {
        out.id = l.id;
    } else if (l.id == b.id) {
        out.id = r.id;
    } else if (r.id == b.id) {
        out.id = l.id;
    } else {
        out.id = l.id.is_valid() ? l.id : r.id;
    }

    const std::string_view owner = b.name;
    merge_field_3way(b.parent, l.parent, r.parent, out.parent, owner, "parent", fmt_str, conflicts);
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.rot, l.rot, r.rot, out.rot, owner, "rot", fmt_f3, conflicts);
    merge_field_3way(b.scale, l.scale, r.scale, out.scale, owner, "scale", fmt_f3, conflicts);
    merge_field_3way(b.mesh, l.mesh, r.mesh, out.mesh, owner, "mesh", fmt_str, conflicts);
    merge_field_3way(b.material_graph_uri, l.material_graph_uri, r.material_graph_uri, out.material_graph_uri, owner, "material_graph_uri", fmt_str, conflicts);
    merge_field_3way(b.visible, l.visible, r.visible, out.visible, owner, "visible", fmt_bool, conflicts);

    if (b.material && l.material && r.material) {
        out.material = SceneMaterial{};
        merge_material_3way(*b.material, *l.material, *r.material, *out.material, owner, conflicts);
    } else {
        merge_optional_component_3way(b.material, l.material, r.material, out.material, owner, "material", conflicts);
    }

    if (b.physics && l.physics && r.physics) {
        out.physics = ScenePhysics{};
        merge_physics_3way(*b.physics, *l.physics, *r.physics, *out.physics, owner, conflicts);
    } else {
        merge_optional_component_3way(b.physics, l.physics, r.physics, out.physics, owner, "physics", conflicts);
    }

    if (b.script && l.script && r.script) {
        out.script = SceneScript{};
        merge_script_3way(*b.script, *l.script, *r.script, *out.script, owner, conflicts);
    } else {
        merge_optional_component_3way(b.script, l.script, r.script, out.script, owner, "script", conflicts);
    }

    merge_optional_component_3way(b.character_controller, l.character_controller, r.character_controller, out.character_controller, owner, "character_controller", conflicts);
    merge_optional_component_3way(b.nav_agent, l.nav_agent, r.nav_agent, out.nav_agent, owner, "nav_agent", conflicts);
    merge_optional_component_3way(b.nav_obstacle, l.nav_obstacle, r.nav_obstacle, out.nav_obstacle, owner, "nav_obstacle", conflicts);
    merge_optional_component_3way(b.particle_emitter, l.particle_emitter, r.particle_emitter, out.particle_emitter, owner, "particle_emitter", conflicts);
    merge_optional_component_3way(b.terrain, l.terrain, r.terrain, out.terrain, owner, "terrain", conflicts);
    merge_optional_component_3way(b.foliage, l.foliage, r.foliage, out.foliage, owner, "foliage", conflicts);
    merge_optional_component_3way(b.skeleton, l.skeleton, r.skeleton, out.skeleton, owner, "skeleton", conflicts);
    merge_optional_component_3way(b.audio, l.audio, r.audio, out.audio, owner, "audio", conflicts);
    merge_optional_component_3way(b.network, l.network, r.network, out.network, owner, "network", conflicts);
    merge_optional_component_3way(b.ai_agent, l.ai_agent, r.ai_agent, out.ai_agent, owner, "ai_agent", conflicts);
    merge_optional_component_3way(b.cloth, l.cloth, r.cloth, out.cloth, owner, "cloth", conflicts);
    merge_optional_component_3way(b.hair, l.hair, r.hair, out.hair, owner, "hair", conflicts);
    merge_optional_component_3way(b.atmosphere, l.atmosphere, r.atmosphere, out.atmosphere, owner, "atmosphere", conflicts);
    merge_optional_component_3way(b.volumetric_clouds, l.volumetric_clouds, r.volumetric_clouds, out.volumetric_clouds, owner, "volumetric_clouds", conflicts);
    auto fmt_custom_comps = [](const std::vector<std::pair<std::string, JsonValue>>& cc) -> std::string {
        return std::format("{} custom component(s)", cc.size());
    };
    merge_field_3way(b.custom_components, l.custom_components, r.custom_components, out.custom_components,
                     owner, "custom_components", fmt_custom_comps, conflicts);
}

void merge_prefab_instance_3way(const ScenePrefabInstance& b,
                                const ScenePrefabInstance& l,
                                const ScenePrefabInstance& r,
                                ScenePrefabInstance& out,
                                std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    out.instance_id = l.instance_id.is_valid() ? l.instance_id : r.instance_id;
    const std::string owner = "prefab:" + b.name;
    merge_field_3way(b.prefab_uri, l.prefab_uri, r.prefab_uri, out.prefab_uri, owner, "prefab_uri", fmt_str, conflicts);
    merge_field_3way(b.parent, l.parent, r.parent, out.parent, owner, "parent", fmt_str, conflicts);
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.rot, l.rot, r.rot, out.rot, owner, "rot", fmt_f3, conflicts);
    merge_field_3way(b.scale, l.scale, r.scale, out.scale, owner, "scale", fmt_f3, conflicts);
    auto fmt_ov = [](const std::vector<PrefabOverride>& ovs) -> std::string {
        return std::format("{} override(s)", ovs.size());
    };
    merge_field_3way(b.overrides, l.overrides, r.overrides, out.overrides, owner, "overrides", fmt_ov, conflicts);
}

template <typename Item, typename MergeFn>
void merge_named_collection_3way(const std::vector<Item>& base_items,
                                 const std::vector<Item>& local_items,
                                 const std::vector<Item>& remote_items,
                                 std::vector<Item>& out_items,
                                 std::string_view kind_prefix,
                                 std::string_view kind_field,
                                 MergeFn&& merge_fn,
                                 std::vector<SceneMergeConflict>& conflicts) {
    std::unordered_map<std::string, size_t> base_idx;
    std::unordered_map<std::string, size_t> local_idx;
    std::unordered_map<std::string, size_t> remote_idx;
    base_idx.reserve(base_items.size());
    local_idx.reserve(local_items.size());
    remote_idx.reserve(remote_items.size());

    std::vector<std::string> ordered_names;
    ordered_names.reserve(base_items.size() + local_items.size() + remote_items.size());
    std::unordered_set<std::string> seen;

    auto register_items = [&](const std::vector<Item>& vec, std::unordered_map<std::string, size_t>& idx_map) {
        for (size_t i = 0; i < vec.size(); ++i) {
            idx_map.emplace(vec[i].name, i);
            if (seen.insert(vec[i].name).second) {
                ordered_names.push_back(vec[i].name);
            }
        }
    };
    register_items(base_items, base_idx);
    register_items(local_items, local_idx);
    register_items(remote_items, remote_idx);

    for (const std::string& name : ordered_names) {
        const auto bit = base_idx.find(name);
        const auto lit = local_idx.find(name);
        const auto rit = remote_idx.find(name);

        const bool in_b = (bit != base_idx.end());
        const bool in_l = (lit != local_idx.end());
        const bool in_r = (rit != remote_idx.end());

        const std::string owner_label = kind_prefix.empty() ? name : (std::string(kind_prefix) + name);

        if (in_b && in_l && in_r) {
            Item merged{};
            merge_fn(base_items[bit->second], local_items[lit->second], remote_items[rit->second], merged, conflicts);
            out_items.push_back(std::move(merged));
        } else if (in_b && in_l && !in_r) {
            // Remote deleted it
            if (local_items[lit->second] == base_items[bit->second]) {
                // Local untouched -> honor remote deletion
            } else {
                // Local modified while remote deleted -> conflict, preserve local in merged_doc
                conflicts.push_back(SceneMergeConflict{
                    owner_label,
                    std::string(kind_field),
                    "<present>",
                    "<modified>",
                    "<deleted>"
                });
                out_items.push_back(local_items[lit->second]);
            }
        } else if (in_b && !in_l && in_r) {
            // Local deleted it
            if (remote_items[rit->second] == base_items[bit->second]) {
                // Remote untouched -> honor local deletion
            } else {
                // Local deleted while remote modified -> conflict, preserve remote/local bias
                conflicts.push_back(SceneMergeConflict{
                    owner_label,
                    std::string(kind_field),
                    "<present>",
                    "<deleted>",
                    "<modified>"
                });
            }
        } else if (in_b && !in_l && !in_r) {
            // Both deleted -> cleanly removed
        } else if (!in_b && in_l && !in_r) {
            // Added only in local
            out_items.push_back(local_items[lit->second]);
        } else if (!in_b && !in_l && in_r) {
            // Added only in remote
            out_items.push_back(remote_items[rit->second]);
        } else if (!in_b && in_l && in_r) {
            // Added in both
            if (local_items[lit->second] == remote_items[rit->second]) {
                out_items.push_back(local_items[lit->second]);
            } else {
                conflicts.push_back(SceneMergeConflict{
                    owner_label,
                    std::string(kind_field),
                    "<absent>",
                    "<added_local>",
                    "<added_remote>"
                });
                out_items.push_back(local_items[lit->second]);
            }
        }
    }
}

} // namespace

// ============================================================================
// SceneFileLock
// ============================================================================

SceneFileLock::~SceneFileLock() noexcept {
    unlock();
}

SceneFileLock::SceneFileLock(SceneFileLock&& other) noexcept
    : inproc_lock_(std::move(other.inproc_lock_)),
      lock_path_(std::move(other.lock_path_)),
      file_locked_(other.file_locked_) {
    other.file_locked_ = false;
    other.lock_path_.clear();
}

SceneFileLock& SceneFileLock::operator=(SceneFileLock&& other) noexcept {
    if (this != &other) {
        unlock();
        inproc_lock_ = std::move(other.inproc_lock_);
        lock_path_ = std::move(other.lock_path_);
        file_locked_ = other.file_locked_;
        other.file_locked_ = false;
        other.lock_path_.clear();
    }
    return *this;
}

void SceneFileLock::unlock() noexcept {
    if (file_locked_ && !lock_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(lock_path_, ec);
    }
    file_locked_ = false;
    lock_path_.clear();
    if (inproc_lock_.owns_lock()) {
        inproc_lock_.unlock();
    }
}

std::filesystem::path SceneFileLock::lock_path_for(const std::filesystem::path& scene_path) {
    if (scene_path.empty()) {
        return {};
    }
    std::filesystem::path p = scene_path;
    p += ".lock";
    return p;
}

Result<SceneFileLock> SceneFileLock::acquire(const std::filesystem::path& scene_path,
                                             const SceneLockOptions& opts) {
    if (scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty scene path for SceneFileLock"));
    }

    if (scene_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(scene_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory for scene lock: " + ec.message()));
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(opts.timeout_ms);

    std::unique_lock<std::timed_mutex> inproc(mutex_for_path(scene_path), std::defer_lock);
    if (!inproc.try_lock_until(deadline)) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Timed out waiting for in-process scene lock on '" + scene_path.string() + "'"));
    }

    const std::filesystem::path lock_path = lock_path_for(scene_path);
    static std::atomic<uint64_t> s_lock_seq{0u};
    const uint64_t seq = s_lock_seq.fetch_add(1u, std::memory_order_relaxed);

    for (;;) {
        const std::string payload = std::format("pid={}\nseq={}\ntime_ms={}\n",
                                                core::os_pid(),
                                                seq,
                                                unix_epoch_ms());
        std::string err_msg;
        const CreateLockStatus st = try_create_lock_file_exclusive(lock_path, payload, err_msg);
        if (st == CreateLockStatus::Created) {
            SceneFileLock guard;
            guard.inproc_lock_ = std::move(inproc);
            guard.lock_path_ = lock_path;
            guard.file_locked_ = true;
            return guard;
        }
        if (st == CreateLockStatus::Failed) {
            return std::unexpected(make_error(ErrorCode::IoError, std::move(err_msg)));
        }

        // AlreadyExists: check for stale lock (dead PID or expired age)
        if (is_lock_file_stale(lock_path, opts.stale_age_ms)) {
            try_break_stale_lock(lock_path);
            continue;
        }

        if (std::chrono::steady_clock::now() >= deadline) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Timed out acquiring scene file lock: " + lock_path.string()));
        }

        const uint32_t sleep_ms = std::max<uint32_t>(1u, opts.retry_sleep_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
}

// ============================================================================
// SceneRevision & Atomic CAS Save
// ============================================================================

SceneRevision compute_scene_revision_from_canonical_text(std::string_view canonical_text) {
    const uint64_t h = fnv1a_64(canonical_text);
    return SceneRevision{h, std::format("rev:{:016x}", h)};
}

SceneRevision compute_scene_revision(const SceneDocument& doc) {
    bool needs_ids = false;
    for (const SceneEntity& e : doc.entities) {
        if (!e.id.is_valid()) {
            needs_ids = true;
            break;
        }
    }
    if (!needs_ids) {
        for (const ScenePrefabInstance& pi : doc.prefab_instances) {
            if (!pi.instance_id.is_valid()) {
                needs_ids = true;
                break;
            }
        }
    }
    if (needs_ids) {
        SceneDocument canonical = doc;
        ensure_scene_entity_ids(canonical);
        return compute_scene_revision_from_canonical_text(format_stscene(canonical));
    }
    return compute_scene_revision_from_canonical_text(format_stscene(doc));
}

Result<SceneRevision> parse_scene_revision(std::string_view token) {
    if (token.size() != 20u || !token.starts_with("rev:")) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Invalid scene revision format (expected 'rev:<16-hex>'): " + std::string(token)));
    }
    uint64_t hash = 0u;
    std::string norm = "rev:";
    norm.reserve(20u);
    for (size_t i = 4u; i < 20u; ++i) {
        const char c = token[i];
        uint64_t nib = 0u;
        if (c >= '0' && c <= '9') {
            nib = static_cast<uint64_t>(c - '0');
            norm.push_back(c);
        } else if (c >= 'a' && c <= 'f') {
            nib = static_cast<uint64_t>(10 + (c - 'a'));
            norm.push_back(c);
        } else if (c >= 'A' && c <= 'F') {
            nib = static_cast<uint64_t>(10 + (c - 'A'));
            norm.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Invalid hex digit in scene revision: " + std::string(token)));
        }
        hash = (hash << 4u) | nib;
    }
    return SceneRevision{hash, std::move(norm)};
}

Result<SceneRevision> read_scene_revision(const std::filesystem::path& path) {
    auto doc_res = load_stscene(path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return compute_scene_revision(*doc_res);
}

Status save_stscene_atomic(const std::filesystem::path& path,
                           const SceneDocument& doc,
                           std::string_view expected_disk_rev,
                           SceneRevision* out_new_rev,
                           SaveConflictInfo* out_conflict,
                           const SceneLockOptions& lock_opts) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_stscene_atomic"));
    }

    {
        std::error_code pre_ec;
        if (std::filesystem::exists(path, pre_ec) && !pre_ec) {
            if (std::filesystem::is_directory(path, pre_ec) && !pre_ec) {
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Target scene path is a directory: " + path.string()));
            }
            const auto perms = std::filesystem::status(path, pre_ec).permissions();
            if (!pre_ec && (perms & (std::filesystem::perms::owner_write |
                                     std::filesystem::perms::group_write |
                                     std::filesystem::perms::others_write)) == std::filesystem::perms::none) {
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Target scene file is read-only: " + path.string()));
            }
        }
    }

    std::string expected_norm;
    if (!expected_disk_rev.empty()) {
        auto parsed_rev = parse_scene_revision(expected_disk_rev);
        if (!parsed_rev) {
            return std::unexpected(parsed_rev.error());
        }
        expected_norm = std::move(parsed_rev->token);
    }

    auto lock_res = SceneFileLock::acquire(path, lock_opts);
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }

    if (!expected_norm.empty()) {
        std::error_code ec;
        const bool exists = std::filesystem::exists(path, ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed checking scene existence: " + ec.message()));
        }
        if (!exists) {
            if (out_conflict) {
                *out_conflict = SaveConflictInfo{expected_norm, ""};
            }
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Scene revision conflict on '{}': expected {}, actual <missing>",
                            path.filename().string(), expected_norm)));
        }

        auto disk_rev_res = read_scene_revision(path);
        std::string actual_token;
        if (disk_rev_res) {
            actual_token = disk_rev_res->token;
        } else {
            // File exists on disk but is unparseable -> refuse silent CAS clobber
            actual_token = "<unparseable>";
        }

        if (actual_token != expected_norm) {
            if (out_conflict) {
                *out_conflict = SaveConflictInfo{expected_norm, actual_token};
            }
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Scene revision conflict on '{}': expected {}, actual {}",
                            path.filename().string(), expected_norm, actual_token)));
        }
    }

    const std::string text = format_stscene(doc);
    const SceneRevision new_rev = compute_scene_revision(doc);

    static std::atomic<uint64_t> s_tmp_seq{0u};
    const uint64_t seq = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), seq);
    TempFileGuard tmp_guard(tmp_path);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to open temp scene file: " + tmp_path.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temp scene file: " + tmp_path.string()));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp_path, path); !st) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic replace failed for '" + path.string() + "': " + st.error().message));
    }
    tmp_guard.release();

    if (out_new_rev) {
        *out_new_rev = new_rev;
    }
    return {};
}

// ============================================================================
// 3-Way SceneDocument Merge
// ============================================================================

SceneMergeResult merge_scene_documents(const SceneDocument& base_doc,
                                       const SceneDocument& local_doc,
                                       const SceneDocument& remote_doc) {
    SceneDocument norm_base = base_doc;
    SceneDocument norm_local = local_doc;
    SceneDocument norm_remote = remote_doc;
    ensure_scene_entity_ids(norm_base);
    ensure_scene_entity_ids(norm_local);
    ensure_scene_entity_ids(norm_remote);

    SceneMergeResult result{};
    SceneDocument& out = result.merged_doc;

    out.schema_version = std::max({norm_base.schema_version, norm_local.schema_version, norm_remote.schema_version});
    merge_field_3way(norm_base.name, norm_local.name, norm_remote.name, out.name,
                     "<scene>", "name", fmt_str, result.conflicts);

    merge_settings_3way(norm_base.settings, norm_local.settings, norm_remote.settings,
                        out.settings, result.conflicts);

    merge_named_collection_3way(norm_base.cameras, norm_local.cameras, norm_remote.cameras,
                                out.cameras, "camera:", "camera", merge_camera_3way, result.conflicts);

    merge_named_collection_3way(norm_base.lights, norm_local.lights, norm_remote.lights,
                                out.lights, "light:", "light", merge_light_3way, result.conflicts);

    merge_named_collection_3way(norm_base.entities, norm_local.entities, norm_remote.entities,
                                out.entities, "", "entity", merge_entity_3way, result.conflicts);

    merge_named_collection_3way(norm_base.prefab_instances, norm_local.prefab_instances, norm_remote.prefab_instances,
                                out.prefab_instances, "prefab:", "prefab_instance",
                                merge_prefab_instance_3way, result.conflicts);

    // Ensure no dangling parent references resulted from concurrent reparent + delete
    std::unordered_set<std::string> live_entity_names;
    live_entity_names.reserve(out.entities.size());
    for (const SceneEntity& e : out.entities) {
        live_entity_names.insert(e.name);
    }
    for (SceneEntity& e : out.entities) {
        if (!e.parent.empty() && !live_entity_names.contains(e.parent)) {
            result.conflicts.push_back(SceneMergeConflict{
                e.name,
                "parent",
                "",
                e.parent,
                "<parent_deleted>"
            });
            e.parent.clear();
        }
    }

    return result;
}

} // namespace stratum::scene
