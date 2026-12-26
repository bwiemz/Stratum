#pragma once

#include "stratum/core/error.hpp"
#include "stratum/scene/scene.hpp"

#include <filesystem>
#include <string>
#include <string_view>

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
                             std::string_view value);

[[nodiscard]] Status cmd_remove(const std::filesystem::path& scene_path,
                                std::string_view entity_name);

[[nodiscard]] Status cmd_validate(const std::filesystem::path& scene_path);

[[nodiscard]] Status cmd_build(const std::filesystem::path& scene_path,
                               const std::filesystem::path& out_dir = {});

int run_authoring_cli(int argc, char** argv);

} // namespace stratum::cli
