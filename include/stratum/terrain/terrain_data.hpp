#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::terrain {

inline constexpr uint32_t kMaxTerrainLayers = 4u;
inline constexpr uint32_t kStHeightMagic = 0x54485453u; // "STHT"
inline constexpr uint32_t kStHeightVersion = 1u;

namespace detail {

template <typename T>
struct TerrainAllocator {
    using value_type = T;

    TerrainAllocator() noexcept = default;
    template <typename U>
    TerrainAllocator(const TerrainAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        return tracked_container_alloc<T>(n * sizeof(T), alignof(T), MemoryTag::Terrain);
    }

    void deallocate(T* p, size_t n) noexcept {
        if (!p || n == 0u) return;
        tracked_container_free(p, n * sizeof(T), MemoryTag::Terrain);
    }

    template <typename U>
    bool operator==(const TerrainAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using TerrainVector = std::vector<T, TerrainAllocator<T>>;

} // namespace detail

struct TerrainLayerDesc {
    std::string name;
    Float3 albedo{0.5f, 0.5f, 0.5f};
    float roughness = 0.85f;
    float metallic = 0.0f;
    float tiling = 12.0f;
    std::string albedo_tex;
    uint64_t albedo_tex_id = 0u;

    bool operator==(const TerrainLayerDesc&) const = default;
};

struct TerrainProceduralParams {
    uint32_t seed = 1337u;
    uint32_t octaves = 5u;
    float frequency = 0.035f;
    float lacunarity = 2.05f;
    float gain = 0.5f;
    float ridge_weight = 0.25f;
    float flat_center_radius = 0.0f;
    float flat_center_blend = 0.0f;
    float flat_center_height = 0.0f;
    Float2 flat_center_xz{0.0f, 0.0f};

    bool operator==(const TerrainProceduralParams&) const = default;
};

struct TerrainAutoSplatParams {
    float rock_slope_deg = 32.0f;
    float snow_height_frac = 0.72f;
    float dirt_height_frac = 0.25f;

    bool operator==(const TerrainAutoSplatParams&) const = default;
};

// Pure-CPU heightmap + 4-layer RGBA8 splatmap landscape data tracked under MemoryTag::Terrain.
// Triangle split convention (shared identically by sampling, CDLOD, physics, and NavMesh):
//   Cell (ix, iz) has corners p00=(ix,iz), p10=(ix+1,iz), p01=(ix,iz+1), p11=(ix+1,iz+1).
//   Diagonal runs from p00 to p11:
//     - Tri A (u <= v): (p00, p01, p11)  [CCW from +Y]
//     - Tri B (u >  v): (p00, p11, p10)  [CCW from +Y]
class TerrainData {
public:
    TerrainData();
    ~TerrainData() = default;

    TerrainData(const TerrainData&) = default;
    TerrainData& operator=(const TerrainData&) = default;
    TerrainData(TerrainData&&) noexcept = default;
    TerrainData& operator=(TerrainData&&) noexcept = default;

    void clear() noexcept;
    [[nodiscard]] bool is_valid() const noexcept { return width_ >= 2u && depth_ >= 2u && heights_.size() == static_cast<size_t>(width_) * depth_; }

    // Create a flat terrain centered around XZ=(0,0) with local origin (-world_size_x/2, 0, -world_size_z/2).
    [[nodiscard]] Status create_flat(uint32_t width,
                                     uint32_t depth,
                                     float world_size_x,
                                     float world_size_z,
                                     float base_height = 0.0f,
                                     float height_scale = 12.0f);

    // Deterministic procedural FBM + ridged multifractal terrain generator (bit-exact across compilers).
    [[nodiscard]] Status generate_procedural(uint32_t width,
                                             uint32_t depth,
                                             float world_size_x,
                                             float world_size_z,
                                             float height_scale,
                                             const TerrainProceduralParams& params = {},
                                             const TerrainAutoSplatParams& splat_params = {});

    // Computes normalized RGBA8 4-layer splat weights (sum == 255) from vertex height and slope.
    void auto_splat_by_height_and_slope(const TerrainAutoSplatParams& params = {});

    // Binary .stheight persistence (magic "STHT", version 1, FNV-1a checksum, atomic replace).
    [[nodiscard]] Status save_stheight(const std::filesystem::path& path) const;
    [[nodiscard]] static Result<TerrainData> load_stheight(const std::filesystem::path& path);

    // Grayscale PNG / PPM / TGA heightmap image loader & 8-bit PPM exporter (zero SDL3/Vulkan deps).
    [[nodiscard]] static Result<TerrainData> load_heightmap_image(
        const std::filesystem::path& path,
        float world_size_x,
        float world_size_z,
        float height_scale,
        const TerrainAutoSplatParams& splat_params = {});
    [[nodiscard]] Status save_heightmap_ppm(const std::filesystem::path& path) const;

    [[nodiscard]] std::shared_ptr<TerrainData> clone() const;

    // Grid & world-space geometry accessors
    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t depth() const noexcept { return depth_; }
    [[nodiscard]] float world_size_x() const noexcept { return world_size_x_; }
    [[nodiscard]] float world_size_z() const noexcept { return world_size_z_; }
    [[nodiscard]] float height_scale() const noexcept { return height_scale_; }
    [[nodiscard]] Float3 origin() const noexcept { return origin_; }
    void set_origin(Float3 origin) noexcept {
        if (std::isfinite(origin.x) && std::isfinite(origin.y) && std::isfinite(origin.z)) {
            origin_ = origin;
        }
    }

    [[nodiscard]] float cell_size_x() const noexcept {
        return (width_ > 1u) ? (world_size_x_ / static_cast<float>(width_ - 1u)) : 1.0f;
    }
    [[nodiscard]] float cell_size_z() const noexcept {
        return (depth_ > 1u) ? (world_size_z_ / static_cast<float>(depth_ - 1u)) : 1.0f;
    }

    [[nodiscard]] float min_height() const noexcept { return min_height_; }
    [[nodiscard]] float max_height() const noexcept { return max_height_; }
    [[nodiscard]] AABB local_bounds() const noexcept;
    [[nodiscard]] AABB world_bounds(Vec3 entity_offset = Vec3::zero()) const noexcept;

    [[nodiscard]] float height_at(uint32_t x, uint32_t z) const noexcept;
    void set_height_at(uint32_t x, uint32_t z, float h) noexcept;

    [[nodiscard]] Vec3 vertex_local_pos(uint32_t x, uint32_t z) const noexcept;
    [[nodiscard]] Vec3 vertex_world_pos(uint32_t x, uint32_t z, Vec3 entity_offset = Vec3::zero()) const noexcept;
    [[nodiscard]] Vec3 vertex_normal(uint32_t x, uint32_t z) const noexcept;

    // Exact triangle-consistent local/world height & normal sampling
    [[nodiscard]] bool contains_local_xz(float lx, float lz) const noexcept;
    [[nodiscard]] float sample_height_local(float lx, float lz) const noexcept;
    [[nodiscard]] float sample_height(float wx, float wz, Vec3 entity_offset = Vec3::zero()) const noexcept;
    [[nodiscard]] Vec3 sample_triangle_normal_local(float lx, float lz) const noexcept;
    [[nodiscard]] Vec3 sample_normal_local(float lx, float lz) const noexcept;
    [[nodiscard]] Vec3 sample_normal(float wx, float wz, Vec3 entity_offset = Vec3::zero()) const noexcept;

    // 4-layer normalized RGBA8 splatmap accessors (sum of 4 channels always == 255)
    [[nodiscard]] Float4 splat_at(uint32_t x, uint32_t z) const noexcept;
    void set_splat_weights(uint32_t x, uint32_t z, Float4 weights) noexcept;
    void set_splat_rgba8(uint32_t x, uint32_t z, uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept;
    [[nodiscard]] Float4 sample_splat_local(float lx, float lz) const noexcept;
    [[nodiscard]] Float4 sample_splat(float wx, float wz, Vec3 entity_offset = Vec3::zero()) const noexcept {
        if (!std::isfinite(wx) || !std::isfinite(wz) ||
            !std::isfinite(entity_offset.x) || !std::isfinite(entity_offset.z)) {
            return Float4{1.0f, 0.0f, 0.0f, 0.0f};
        }
        return sample_splat_local(wx - entity_offset.x, wz - entity_offset.z);
    }

    static void normalize_splat_rgba8(uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& a) noexcept;

    // Layer PBR metadata
    [[nodiscard]] const std::array<TerrainLayerDesc, kMaxTerrainLayers>& layers() const noexcept { return layers_; }
    [[nodiscard]] std::array<TerrainLayerDesc, kMaxTerrainLayers>& layers() noexcept { return layers_; }

    // Raw buffers & revision tracking
    [[nodiscard]] const detail::TerrainVector<float>& heights() const noexcept { return heights_; }
    [[nodiscard]] detail::TerrainVector<float>& heights() noexcept { return heights_; }
    [[nodiscard]] const detail::TerrainVector<uint8_t>& splat() const noexcept { return splat_; }
    [[nodiscard]] detail::TerrainVector<uint8_t>& splat() noexcept { return splat_; }

    void recompute_bounds() noexcept;
    [[nodiscard]] uint64_t revision() const noexcept { return revision_; }
    void bump_revision() noexcept { ++revision_; }
    [[nodiscard]] uint64_t compute_checksum() const noexcept;

private:
    static std::array<TerrainLayerDesc, kMaxTerrainLayers> default_layers();

    uint32_t width_ = 0u;
    uint32_t depth_ = 0u;
    float world_size_x_ = 64.0f;
    float world_size_z_ = 64.0f;
    float height_scale_ = 12.0f;
    Float3 origin_{-32.0f, 0.0f, -32.0f};
    float min_height_ = 0.0f;
    float max_height_ = 0.0f;
    uint64_t revision_ = 1u;

    detail::TerrainVector<float> heights_;
    detail::TerrainVector<uint8_t> splat_;
    std::array<TerrainLayerDesc, kMaxTerrainLayers> layers_;
};

// Convenience helper for extracting strongly-typed TerrainData from a type-erased TerrainComponent.
template <typename TerrainComp>
[[nodiscard]] inline std::shared_ptr<TerrainData> terrain_data_from_component(const TerrainComp& comp) noexcept {
    return std::static_pointer_cast<TerrainData>(comp.terrain_data);
}

} // namespace stratum::terrain
