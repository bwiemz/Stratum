#pragma once

#include "stratum/core/error.hpp"
#include "stratum/scripting/blueprint_graph.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <filesystem>
#include <string_view>

namespace stratum::scripting {

// Compiles a validated dual-flow BlueprintGraph directly into zero-allocation ScriptVm
// register bytecode with exact `pc -> node_id` source map and variable watch metadata.
[[nodiscard]] Result<ScriptProgram> compile_blueprint(const BlueprintGraph& graph);

// Parses (`.stbp` text DSL or Blueprint JSON), validates, and compiles into ScriptProgram.
[[nodiscard]] Result<ScriptProgram> compile_blueprint_source(std::string_view source);

// Loads a `.stbp` or Blueprint JSON file from disk and compiles into ScriptProgram.
[[nodiscard]] Result<ScriptProgram> compile_blueprint_file(const std::filesystem::path& path);

} // namespace stratum::scripting
