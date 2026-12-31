#pragma once

#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/assets/gltf_export.hpp"
#include "stratum/core/error.hpp"
#include "stratum/scene/deploy_verifier.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/world_partition.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::cli {

struct AddEntityOptions {
    std::string name;
    std::string parent;
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 rot{0.0f, 0.0f, 0.0f};
    Float3 scale{1.0f, 1.0f, 1.0f};
    std::string mesh;
    bool visible = true;

    bool has_material = false;
    scene::SceneMaterial material{};

    bool has_physics = false;
    scene::ScenePhysics physics{};

    std::string expected_revision;
    std::string* out_new_revision = nullptr;
};

struct BuildOptions {
    std::filesystem::path out_dir;
    std::filesystem::path cache_dir;
    std::optional<assets::TextureCompression> compression_override;
    bool force_recook = false;
    bool incremental = true;
    bool check_deps = true;
    bool strict_deps = false;
    bool deploy = false;
    std::string target_platform = "auto"; // "auto" | "linux" | "windows" | "macos" | "all"
    std::filesystem::path runtime_binary;
    std::filesystem::path shader_dir;
    std::vector<std::filesystem::path> plugin_paths;
    bool bundle_runtime = true;
    bool bundle_shaders = true;
    bool bundle_plugins = true;
};

[[nodiscard]] Status cmd_init(const std::filesystem::path& dir,
                              std::string_view project_name = {});

[[nodiscard]] Result<std::string> cmd_inspect(const std::filesystem::path& scene_path,
                                              bool json_output = false);

[[nodiscard]] Status cmd_add(const std::filesystem::path& scene_path,
                             const AddEntityOptions& options);

[[nodiscard]] Status cmd_set(const std::filesystem::path& scene_path,
                             std::string_view entity_name,
                             std::string_view key,
                             std::string_view value,
                             std::string_view expected_revision = {},
                             std::string* out_new_revision = nullptr);

[[nodiscard]] Status cmd_remove(const std::filesystem::path& scene_path,
                                std::string_view entity_name,
                                std::string_view expected_revision = {},
                                std::string* out_new_revision = nullptr);

[[nodiscard]] Status cmd_validate(const std::filesystem::path& scene_path);

[[nodiscard]] Status cmd_build(const std::filesystem::path& scene_path,
                               const std::filesystem::path& out_dir = {});
[[nodiscard]] Status cmd_build(const std::filesystem::path& scene_path,
                               const BuildOptions& options);

[[nodiscard]] scene::DeployVerifyReport cmd_deploy_verify(
    const scene::DeployVerifyOptions& options);

[[nodiscard]] Result<assets::CookReport> cmd_cook(const std::filesystem::path& scene_path,
                                                  const assets::CookOptions& options = {});

[[nodiscard]] Result<assets::IncrementalCookReport> cmd_cook_incremental(
    const assets::IncrementalCookConfig& config);

int run_cook_cli(int argc, char** argv);

[[nodiscard]] Result<scene::GltfImportResult> cmd_import(const std::filesystem::path& input_path,
                                                         const scene::GltfImportOptions& options = {});

[[nodiscard]] Result<assets::GltfExportResult> cmd_export(const std::filesystem::path& scene_path,
                                                          const std::filesystem::path& output_path,
                                                          const assets::GltfExportOptions& options = {});

[[nodiscard]] Result<scene::PartitionResult> cmd_partition(
    const std::filesystem::path& scene_path,
    const std::filesystem::path& out_dir,
    const scene::PartitionOptions& options = {});

[[nodiscard]] Result<std::string> cmd_assets_scan(const std::filesystem::path& dir,
                                                  bool json_output = false);
[[nodiscard]] Result<std::string> cmd_assets_list(const std::filesystem::path& dir,
                                                  std::optional<assets::AssetType> filter = std::nullopt,
                                                  bool json_output = false);
[[nodiscard]] Result<std::string> cmd_assets_deps(const std::filesystem::path& dir,
                                                  std::string_view uuid_or_path,
                                                  bool transitive = true,
                                                  bool reverse = false,
                                                  bool json_output = false);
[[nodiscard]] Status cmd_assets_reimport(const std::filesystem::path& dir,
                                         std::string_view uuid_or_path,
                                         std::optional<assets::TextureImportSettings> tex_settings,
                                         std::optional<assets::MeshImportSettings> mesh_settings);

[[nodiscard]] Result<std::filesystem::path> cmd_plugin_new(
    std::string_view plugin_name,
    const std::filesystem::path& parent_dir = std::filesystem::path("."));

int run_authoring_cli(int argc, char** argv);

} // namespace stratum::cli
