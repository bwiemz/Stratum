#pragma once

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/render/hardware_validation.hpp"
#include "stratum/scene/material_graph.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::render::hwval_detail {

inline constexpr uint64_t kValidationVtAssetId = 0x56540066ULL;

[[nodiscard]] Quat look_at_quat(Float3 pos, Float3 target) noexcept;

// Generates procedural albedo, tangent-space normal, ORM, and emissive RGBA8 textures
// and registers them into `assets`.
struct PbrTextureBundle {
    uint64_t albedo_id = 0ULL;
    uint64_t normal_id = 0ULL;
    uint64_t orm_id = 0ULL;
    uint64_t emissive_id = 0ULL;
};

[[nodiscard]] PbrTextureBundle register_procedural_pbr_textures(assets::AssetRegistry& assets);

// 1. PBR bindless + TBN normal/ORM/emissive + 3-cascade CSM shadows
void build_pbr_csm_scene(ecs::World& world, assets::AssetRegistry& assets);

// 2. Skinned skeletal character animation + procedural 2-bone IK
struct SkinnedIkSceneSetup {
    animation::SkinnedMeshAsset skinned_asset{};
    ecs::Entity character_entity = ecs::Entity::null();
    animation::TwoBoneIkParams ik_params{};
};

[[nodiscard]] SkinnedIkSceneSetup build_skinned_ik_scene(
    ecs::World& world,
    assets::AssetRegistry& assets);

// 3. Next-Gen DDGI + Volumetric Clouds & Atmospheric Scattering
void build_ddgi_atmosphere_scene(ecs::World& world, assets::AssetRegistry& assets);

// 4. Virtualized Geometry + Virtual Texturing
void build_vgeo_vt_scene(ecs::World& world,
                         assets::AssetRegistry& assets,
                         uint64_t& out_vt_asset_id);

// 5. Hardware Ray Tracing vs DDGI/SSR Fallback
void build_ray_tracing_scene(ecs::World& world, assets::AssetRegistry& assets);

// 6. Cloth/Hair + Particles + Post-FX (Bloom, SSAO, TAA, Bokeh DOF, Upscaling + Recovery)
struct ClothHairPostFxSceneHandles {
    ecs::Entity cloth_entity = ecs::Entity::null();
    ecs::Entity hair_entity = ecs::Entity::null();
    ecs::Entity emitter_entity = ecs::Entity::null();
};

[[nodiscard]] ClothHairPostFxSceneHandles build_cloth_hair_postfx_scene(
    ecs::World& world,
    assets::AssetRegistry& assets,
    bool enable_gpu_cloth_hair);

// 7. Custom .stmat v2 Shader + Runtime UI Overlay
[[nodiscard]] scene::MaterialGraph build_validation_stmat_v2_graph();

struct CustomMatSceneHandles {
    ecs::Entity hero_entity = ecs::Entity::null();
};

[[nodiscard]] CustomMatSceneHandles build_custom_mat_ui_scene(
    ecs::World& world,
    assets::AssetRegistry& assets);

// Demo scene & plugin discovery (Aether Citadel + Solaris Vanguard)
[[nodiscard]] std::filesystem::path discover_project_root(
    const std::filesystem::path& explicit_root);

[[nodiscard]] std::filesystem::path resolve_demo_scene_path(
    const std::filesystem::path& project_root,
    std::string_view relative_scene_path);

[[nodiscard]] std::vector<std::filesystem::path> discover_demo_plugins(
    const std::filesystem::path& project_root,
    std::string_view game_name,
    std::span<const std::filesystem::path> extra_plugins);

// Resolves the validated list of features to execute given `config.feature_filter`.
[[nodiscard]] Result<std::vector<std::string>> resolve_requested_features(
    const std::vector<std::string>& feature_filter);

// Optional capture file writer (PNG via visual_regression save_visual_image).
[[nodiscard]] Result<std::filesystem::path> save_rgba8_capture_png(
    const std::filesystem::path& captures_dir,
    std::string_view device_tag,
    std::string_view feature_id,
    std::span<const uint8_t> rgba8,
    uint32_t width,
    uint32_t height);

[[nodiscard]] Result<std::filesystem::path> save_cross_gpu_diff_png(
    const std::filesystem::path& captures_dir,
    std::string_view pair_tag,
    std::string_view feature_id,
    std::span<const uint8_t> rgba8_a,
    std::span<const uint8_t> rgba8_b,
    uint32_t width,
    uint32_t height);

// Computes aggregate counts and overall pass/fail on a report.
void finalize_report_summary(HardwareRenderValidationReport& report,
                             uint64_t baseline_live_bytes) noexcept;

} // namespace stratum::render::hwval_detail
