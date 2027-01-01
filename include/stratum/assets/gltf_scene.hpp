#pragma once

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::assets {

inline constexpr uint32_t kGlbMagic = 0x46546C67u;        // "glTF"
inline constexpr uint32_t kGlbVersion2 = 2u;
inline constexpr uint32_t kGlbChunkTypeJson = 0x4E4F534Au; // "JSON"
inline constexpr uint32_t kGlbChunkTypeBin = 0x004E4942u;  // "BIN\0"

// MaterialComponent::flags bit masks populated by glTF/GLB importer
inline constexpr uint32_t kMaterialFlagAlphaMask   = 1u << 0;
inline constexpr uint32_t kMaterialFlagAlphaBlend  = 1u << 1;
inline constexpr uint32_t kMaterialFlagDoubleSided = 1u << 2;

struct GlbChunks {
    std::string_view json;
    std::span<const uint8_t> bin;
};

enum class GltfAlphaMode : uint8_t {
    Opaque = 0,
    Mask = 1,
    Blend = 2,
};

enum class GltfLightType : uint8_t {
    Directional = 0,
    Point = 1,
    Spot = 2,
};

struct GltfImage {
    std::string name;
    std::string mime_type;
    std::string source_uri;
    std::vector<uint8_t> encoded_bytes;
    bool embedded = false;
};

struct GltfTextureRef {
    int32_t image_index = -1;
    uint32_t tex_coord = 0;
    float scale = 1.0f;    // normalTexture.scale
    float strength = 1.0f; // occlusionTexture.strength

    [[nodiscard]] constexpr bool valid() const noexcept {
        return image_index >= 0;
    }
};

struct GltfStratumExtras {
    std::string entity_id;
    std::string material_graph_uri;
    std::string anim_graph_uri;
    std::string prefab_uri;
    std::string scene_revision;
    std::string export_scope; // "full" | "selection" (optional)
    // Optional collider proxy physics metadata (when exported from Stratum)
    std::string physics_body;
    float physics_mass = -1.0f;
    float physics_restitution = -1.0f;
    float physics_friction = -1.0f;
    uint32_t physics_collision_layer = 0u;
    uint32_t physics_collision_mask = 0u;
    bool has_physics_trigger = false;
    bool physics_is_trigger = false;
    bool has_physics_ccd = false;
    bool physics_enable_ccd = false;
    std::vector<std::pair<std::string, std::string>> custom_props;

    [[nodiscard]] bool empty() const noexcept {
        return entity_id.empty() && material_graph_uri.empty() &&
               anim_graph_uri.empty() && prefab_uri.empty() &&
               scene_revision.empty() && export_scope.empty() &&
               physics_body.empty() && custom_props.empty();
    }
};

struct GltfMaterial {
    std::string name;
    Float4 base_color_factor{1.0f, 1.0f, 1.0f, 1.0f};
    float metallic_factor = 1.0f;
    float roughness_factor = 1.0f;
    Float3 emissive_factor{0.0f, 0.0f, 0.0f};
    float emissive_strength = 1.0f;
    GltfAlphaMode alpha_mode = GltfAlphaMode::Opaque;
    float alpha_cutoff = 0.5f;
    bool double_sided = false;

    // KHR_materials_clearcoat
    bool has_clearcoat = false;
    float clearcoat_factor = 0.0f;
    float clearcoat_roughness_factor = 0.0f;
    GltfTextureRef clearcoat_texture;
    GltfTextureRef clearcoat_roughness_texture;
    GltfTextureRef clearcoat_normal_texture;

    // KHR_materials_sheen
    bool has_sheen = false;
    Float3 sheen_color_factor{0.0f, 0.0f, 0.0f};
    float sheen_roughness_factor = 0.0f;
    GltfTextureRef sheen_color_texture;
    GltfTextureRef sheen_roughness_texture;

    GltfTextureRef base_color_texture;
    GltfTextureRef metallic_roughness_texture;
    GltfTextureRef normal_texture;
    GltfTextureRef occlusion_texture;
    GltfTextureRef emissive_texture;

    GltfStratumExtras stratum_extras;
    std::string extras_json;
};

struct GltfMorphTarget {
    std::string name;
    std::vector<Float3> position_deltas;
    std::vector<Float3> normal_deltas;
};

struct GltfPrimitive {
    MeshData mesh;
    int32_t material_index = -1;
    uint32_t morph_target_count = 0;
    std::vector<GltfMorphTarget> morph_targets;
    bool has_skin_weights = false;
};

struct GltfMesh {
    std::string name;
    std::vector<GltfPrimitive> primitives;
    std::vector<float> morph_weights;
    std::vector<std::string> morph_target_names;
};

struct GltfCamera {
    std::string name;
    bool is_perspective = true;
    float fov_y_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    float aspect_ratio = 0.0f;
};

struct GltfLight {
    std::string name;
    GltfLightType type = GltfLightType::Directional;
    Float3 color{1.0f, 1.0f, 1.0f};
    float intensity = 1.0f;
    float range = 0.0f;
    float inner_cone_angle = 0.0f;
    float outer_cone_angle = kPi * 0.25f;
};

struct GltfNode {
    std::string name;
    int32_t parent_index = -1;
    std::vector<int32_t> children;
    Float3 translation{0.0f, 0.0f, 0.0f};
    Quat rotation = Quat::identity();
    Float3 scale{1.0f, 1.0f, 1.0f};
    int32_t mesh_index = -1;
    int32_t skin_index = -1;
    int32_t camera_index = -1;
    int32_t light_index = -1;
    std::vector<float> morph_weights;
    GltfStratumExtras stratum_extras;
    std::string extras_json;
};

struct GltfSceneDocument {
    std::string name;
    bool is_glb = false;
    std::vector<GltfNode> nodes;
    std::vector<int32_t> root_nodes;
    std::vector<GltfMesh> meshes;
    std::vector<GltfMaterial> materials;
    std::vector<GltfImage> images;
    std::vector<GltfCamera> cameras;
    std::vector<GltfLight> lights;
    uint32_t skin_count = 0;
    uint32_t animation_count = 0;
    uint32_t morph_target_count = 0;
    std::vector<std::string> external_buffer_uris;
    GltfStratumExtras stratum_extras;
    std::string extras_json;
};

// Unpacks a binary GLB 2.0 container into non-owning views of its JSON and optional BIN chunks.
[[nodiscard]] Result<GlbChunks> unpack_glb(std::span<const uint8_t> bytes);

// Parses a full glTF 2.0 JSON document (with optional GLB BIN chunk and base directory for external files).
[[nodiscard]] Result<GltfSceneDocument> parse_gltf_scene(
    std::string_view json_text,
    const std::filesystem::path& base_dir = {},
    std::span<const uint8_t> glb_bin_chunk = {});

// Loads either a .gltf or binary .glb file into a full GltfSceneDocument.
[[nodiscard]] Result<GltfSceneDocument> load_gltf_scene(const std::filesystem::path& path);

// Decodes a GltfImage's encoded bytes (PNG, TGA, PPM) into linear/sRGB RGBA8 TextureData.
[[nodiscard]] Result<TextureData> decode_gltf_image(const GltfImage& image, bool srgb);

// Packs glTF occlusionTexture (R) + metallicRoughnessTexture (G=roughness, B=metallic) into one
// linear RGBA8 Stratum ORM texture: [R=AO, G=Roughness, B=Metallic, A=255].
// Resamples cleanly via bilinear filtering when occlusion and metallicRoughness have different sizes.
// glTF multiplies the metallic texture by its factor, while Stratum's shaders take the larger of MaterialComponent::metallic
// and ORM.B. So the factor goes into B here, and a material with a metallic texture must keep its own metallic value at 0.
[[nodiscard]] Result<TextureData> pack_orm_texture(
    const TextureData* occlusion_tex,
    float occlusion_strength,
    const TextureData* metallic_roughness_tex,
    float metallic_factor = 1.0f);

// Exact inverse of Quat::from_euler_xyz (intrinsic ZYX / extrinsic XYZ), returning degrees.
[[nodiscard]] Float3 quat_to_euler_xyz_deg(Quat q) noexcept;

// Encodes glTF alphaMode/alphaCutoff/doubleSided into MaterialComponent::flags.
[[nodiscard]] uint32_t encode_gltf_material_flags(GltfAlphaMode alpha_mode,
                                                  float alpha_cutoff,
                                                  bool double_sided) noexcept;

} // namespace stratum::assets
