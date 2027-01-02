#if !defined(STRATUM_NO_VULKAN)
#include "stratum/bench/benchmark_suite.hpp"
#include "stratum/bench/perf_regression.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#endif
#include "stratum/assets/texture.hpp"
#include "stratum/audio/spatial_dsp.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/editor/recovery_journal.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/mcp_server.hpp"
#include "stratum/network/dedicated_server.hpp"
#include "stratum/network/scale_load_harness.hpp"
#include "stratum/network/impairment.hpp"
#include "stratum/network/matchmaking.hpp"
#include "stratum/network/replication.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/platform_caps.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/render/hardware_validation.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/pipeline_cache.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/gameplay_debugger.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/sequence_exporter.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/runtime/soak_harness.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/soak_harness.hpp"
#include "stratum/test/visual_regression.hpp"
#include "stratum/world/collab_world.hpp"
#include "stratum/world/pcg_environment.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

void print_root_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Stratum Engine Unified CLI\n"
        "Usage: %.*s <command> [options]\n\n"
        "Authoring Commands:\n"
        "  init <dir> [--name <name>]             Scaffold a new Stratum C++23 project\n"
        "  inspect <scene.stscene> [--json]       Inspect scene hierarchy and components\n"
        "  add <scene.stscene> --name <name> ...  Add an entity to a .stscene file\n"
        "  set <scene.stscene> <ent> <key> <val>  Modify an entity property\n"
        "  remove <scene.stscene> <entity>        Remove an entity from a .stscene file\n"
        "  validate <scene.stscene>               Validate scene schema and references\n"
        "  import <file.gltf|glb> [--out <dir>] [--as prefab|scene] [--name <Name>]\n"
        "                         [--compress none|bc1|bc3|bc5] [--preserve-overrides] [--diff-json] [--json]\n"
        "                                         Import glTF/GLB into cooked .stmesh/.sttex + .stprefab/.stscene\n"
        "  export <scene.stscene> --out <file.glb> [--entities a,b] [--no-colliders] [--json]\n"
        "                                         Export full scene or selected subtrees to binary GLB 2.0\n"
        "  assets <scan|list|deps|reimport> ...   Manage asset UUIDs, .stmeta sidecars, and dependency graph\n"
        "  cook [scene.stscene] [options]         SHA-256 dependency-tracked incremental asset cooker & graph analyzer\n"
        "      [--project <dir>] [--scene <path>] [--out <dir>] [--cache-dir <dir>]\n"
        "      [--incremental|--clean] [--check-deps] [--find-orphans] [--reverse-deps <uri>]\n"
        "      [--dry-run] [--strict] [--compress none|bc1|bc3|bc5] [--json]\n"
        "  partition <scene.stscene> --out <dir> [--cell-size <m>] [--load-radius <m>]\n"
        "                            [--unload-radius <m>] [--hlod-radius <m>] [--json]\n"
        "                                         Split scene into spatial grid cells + HLOD .stpartition\n"
        "  pcg-generate [options]                 Deterministic multi-biome PCG terrain, erosion, splines, settlements & scatter\n"
        "      [--spec <file.stpcg>] [--preset <4x4km|demo>] [--seed <u64>] [--size-m <float>]\n"
        "      [--resolution <N>] [--cells <N>] [--out <dir>] [--bake-cells] [--json]\n"
        "  collab --world <dir> --op <op> [options]\n"
        "                                         Cell/layer collaborative world authoring, kernel leases & 3-way layer merges\n"
        "      --op <init|acquire-lease|renew-lease|release-lease|list-leases|commit-layer|compose-cell|merge-check>\n"
        "      [--author <id>] [--session <id>] [--cell <id>] [--layer <name>] [--entity <name>]\n"
        "      [--priority <i32>] [--ttl-ms <u64>] [--lease-id <id>] [--scene-file <path>]\n"
        "      [--base-scene-file <path>] [--base-revision <rev>] [--policy <fail|merge|force>] [--out <path>] [--json]\n"
        "  vfx-inspect --asset <file.stvfx> [options]\n"
        "                                         Validate, simulate & hot-reload check a .stvfx VFX graph\n"
        "      [--simulate-ticks N] [--dt <sec>] [--ground-y <y>] [--hot-reload-check] [--json]\n"
        "  debug-trace --trace <a.sttrace> [options]\n"
        "                                         Query, diff, root-cause analyze & export repro bundles from .sttrace\n"
        "      [--baseline <b.sttrace>] [--entity <name>] [--category <cat>] [--from-tick N] [--to-tick N]\n"
        "      [--diff] [--why-failed] [--export-repro <dir>] [--scene <path>] [--replay <path>] [--json]\n"
        "  build|package <scene.stscene> [--out <dir>] [--compress none|bc1|bc3|bc5]\n"
        "                        [--incremental|--clean] [--check-deps] [--strict]\n"
        "                        [--deploy] [--target auto|linux|windows|macos|all] [--json]\n"
        "                                         Build relocatable standalone bundle with cooked assets & checksums\n"
        "  deploy verify <bundle_dir> [options]   Verify standalone deployment bundle (checksums, launchers, deps, relocated smoke)\n"
        "      [--target auto|linux|windows|macos|all] [--smoke-frames N]\n"
        "      [--backend auto|vulkan|opengl|software] [--relocate] [--json]\n"
        "  plugin new <name> [--dir <path>]       Scaffold a C++23 plugin linking StratumPluginAPI\n\n"
        "Runtime, Editor & Benchmark Commands:\n"
        "  run <scene.stscene> [options]          Load, simulate, and render a .stscene\n"
        "      [--headless] [--frames N] [--dump-ppm <path>] [--dump-png <path>] [--width W] [--height H]\n"
        "      [--backend auto|vulkan|opengl|software] [--gpu <sel>] [--nextgen] [--plugin <path>]\n"
        "  info [--backends] [--gpu <sel>] [--json]\n"
        "                                         Inspect host platform targets, Vulkan GPUs, & hardware features\n"
        "  editor [scene.stscene] [options]       Launch visual Vulkan+SDL3 scene editor\n"
        "      [--allow-missing-scene] [--headless] [--frames N] [--dump-ppm <path>] [--dump-png <path>]\n"
        "      [--width W] [--height H] [--open-frame-debugger] [--open-memory] [--open-material-editor]\n"
        "      [--open-material <file.stmat>] [--open-shader-debug] [--open-timeline]\n"
        "      [--open-sequence <file.stseq>] [--open-curve-editor] [--timeline-time <sec>] [--nextgen] [--plugin <path>]\n"
        "  render-sequence <scene.stscene> --sequence <file.stseq> --out-dir <dir> [options]\n"
        "                                         Deterministic offline frame-accurate cinematic PNG export + hash manifest\n"
        "      [--fps 24|30|60] [--start S] [--end E] [--width W] [--height H]\n"
        "      [--backend auto|vulkan|opengl|software] [--gpu <sel>] [--nextgen] [--warmup N] [--manifest] [--json]\n"
        "  material-debug <file.stmat> [options]  Inspect, compile, disassemble, and profile a .stmat material graph\n"
        "      [--solo-node <id|name>] [--solo-pin <pin>] [--false-color] [--dump-glsl <out>]\n"
        "      [--disasm] [--complexity] [--target glsl|hlsl|msl|wgsl|all] [--json] [--plugin <path>]\n"
        "  frame-capture <scene.stscene> --out <capture.json> [options]\n"
        "                                         Capture single-frame RenderGraph DAG, CPU flame graph, memory snapshot & pass PNGs\n"
        "      [--trace <chrome.json>] [--pass-png-dir <dir>] [--nextgen] [--gpu <sel>]\n"
        "      [--backend auto|vulkan|opengl|software] [--width W] [--height H] [--frames N] [--sync-validation]\n"
        "  bench [options]                        Run in-process engine benchmarks\n"
        "      [--scene empty|dense|physics|nextgen|all] [--frames N] [--warmup W]\n"
        "      [--width W] [--height H] [--json <path>]\n"
        "  soak --scene <path> [options]          Run long-duration stability & memory leak soak\n"
        "      [--frames N] [--warmup W] [--backend auto|vulkan|opengl|software] [--p3-all]\n"
        "      [--max-rss-growth-mb M] [--max-rss-slope-kb-per-1k K] [--json <path|->]\n"
        "  visual-test --manifest <path> [opts]   Run golden visual regression & GPU sync validation suite\n"
        "      [--case <name>] [--update-golden] [--diff-dir <dir>]\n"
        "      [--backend auto|vulkan|opengl|software] [--gpu <sel>] [--sync-validation] [--json <path|->]\n"
        "  validate-render [options]              Run comprehensive multi-GPU/multi-backend hardware rendering validation\n"
        "      [--all-gpus] [--gpu <index|name>] [--backend all|vulkan|opengl|software]\n"
        "      [--sync-validation] [--best-practices] [--gpu-assisted] [--strict]\n"
        "      [--width W] [--height H] [--feature <id>] [--json]\n"
        "      [--output-report <path>] [--save-captures <dir>] [--plugin <path>]\n"
        "  validate-lwc [options]                 Validate Large-World Coordinates precision at +/-2 km, +/-10 km, +/-100 km\n"
        "      [--distances <csv, default 0,2000,10000,100000>] [--gpu <0|1>]\n"
        "      [--backend cpu|vulkan|software] [--width W] [--height H] [--sync-validation] [--json]\n"
        "  prewarm-cache [options]                Prewarm scene shaders/materials into versioned persistent cache\n"
        "      [--scene <path>] [--dir <path>] [--cache-dir <dir>] [--gpu <sel>]\n"
        "      [--verify-warm] [--sync-validation] [--strict] [--json] [--plugin <path>]\n"
        "  mcp [options]                          Run stdio JSON-RPC 2.0 MCP server (14+ tools)\n"
        "      [--project <dir>] [--scene <path>] [--allow-missing-scene] [--headless] [--plugin <path>]\n"
        "  tool <name> [options]                  Invoke a single structured authoring/debug tool\n"
        "      [--args <json>] [--args-file <path>] [--project <dir>] [--scene <path>] [--allow-missing-scene] [--plugin <path>]\n"
        "  server [options]                       Run headless multi-shard dedicated multiplayer server\n"
        "      [--port P] [--shards N] [--max-clients N] [--tick-rate Hz] [--ticks N]\n"
        "      [--scene <path>] [--loopback-bots N] [--budget-kbps K] [--packet-loss R]\n"
        "      [--net-profile none|lan|wifi|mobile_4g|hostile|blackout_3s] [--json]\n"
        "  net-test [options]                     Run live UDP impaired multiplayer recovery verification\n"
        "      [--profile none|lan|wifi|mobile_4g|hostile|blackout_3s] [--clients N]\n"
        "      [--latency-ms M] [--jitter-ms J] [--burst-loss R] [--reorder-rate R]\n"
        "      [--dup-rate R] [--bw-kbps K] [--blackout-ms M] [--duration-ms M] [--json]\n"
        "  crash-dump [options]                   Capture atomic .stcrash.json diagnostic snapshot or test crash handler\n"
        "      [--out <path>] [--crash-dir <dir>] [--reason <text>] [--test-signal abort|segv] [--json]\n"
        "  recover [scene.stscene] [options]      Inspect, apply, 3-way merge, or discard Editor crash recovery WAL/autosave\n"
        "      [--scene <path>] [--recovery-dir <dir>] [--status|--apply|--merge|--discard] [--force] [--json]\n\n"
        "Global Options:\n"
        "  --plugin <path>                        Load a Stratum plugin shared library (repeatable)\n"
        "  -h, --help                             Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_run_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s run <scene.stscene> [options]\n"
        "  --headless                  Run offscreen without a display server (default 60 frames)\n"
        "  --frames <N>                Number of simulation/render frames to execute\n"
        "  --sim-ticks <N>             Exact fixed simulation ticks to execute (strict tick budget)\n"
        "  --fps <N>                   Simulated headless display refresh rate (1..240, e.g. 30|60|120|240)\n"
        "  --dump-ppm <path>           Write final rendered frame to a binary P6 PPM file\n"
        "  --dump-png <path>           Write final rendered frame to a lossless RGBA8 PNG file\n"
        "  --width <W>                 Render width in pixels (default 1280)\n"
        "  --height <H>                Render height in pixels (default 720)\n"
        "  --backend <name>            Graphics RHI backend: auto|vulkan|opengl|software (default auto)\n"
        "  --gpu <sel>                 Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --nextgen                   Enable Next-Gen rendering (bindless PBR, meshlets, GI, SSAO, bloom, TAA)\n"
        "  --upscaler <mode>           Temporal upscaler: off|auto|native_tsr|dlss|fsr|xess\n"
        "  --upscaler-quality <preset> Quality: native_aa|ultra_quality|quality|balanced|performance|ultra_performance\n"
        "  --upscaler-sharpness <0..1> RCAS/upscaler sharpening strength in [0.0, 1.0] (default 0.35)\n"
        "  --record-replay <path>      Record deterministic fixed-step inputs & checkpoints to .streplay\n"
        "  --replay-out <path>         Alias for --record-replay <path>\n"
        "  --playback-replay <path>    Play back & strictly verify recorded .streplay trace\n"
        "  --replay-in <path>          Alias for --playback-replay <path>\n"
        "  --verify-replay             Require complete replay verification (default on playback)\n"
        "  --fixed-dt <sec>            Fixed simulation timestep in seconds (default 1/60 or replay header)\n"
        "  --seed <u64>                Deterministic RNG seed (default 0)\n"
        "  --plugin <path>             Load a Stratum plugin shared library (repeatable)\n"
        "  --no-auto-plugins           Disable automatic sibling bundle plugin discovery\n"
        "  -h, --help                  Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

#if !defined(STRATUM_NO_VULKAN)
void print_editor_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s editor [scene.stscene] [options]\n"
        "  --headless          Run offscreen without a display server (default 10 frames)\n"
        "  --frames <N>        Number of editor frames to execute\n"
        "  --dump-ppm <path>   Write final editor frame to a binary P6 PPM file\n"
        "  --dump-png <path>   Write final editor frame to a lossless RGBA8 PNG file\n"
        "  --open-frame-debugger  Open the integrated [Frame Debug] panel on startup\n"
        "  --open-memory       Open the integrated [Memory] visualization panel on startup\n"
        "  --open-material-editor Open the integrated [Material Graph] editor panel on startup\n"
        "  --open-material <path> Open a specific .stmat material graph on startup\n"
        "  --open-shader-debug Open the Shader Debug inspector drawer inside Material Graph Editor\n"
        "  --open-timeline     Open the integrated [Timeline / Curve Editor] panel on startup\n"
        "  --open-sequence <p> Open a specific .stseq cinematic sequence in Timeline on startup\n"
        "  --open-curve-editor Open Timeline directly in Curve Editor mode\n"
        "  --timeline-time <s> Initial timeline scrub timestamp in seconds\n"
        "  --width <W>             Window/render width in pixels (default 1280)\n"
        "  --height <H>            Window/render height in pixels (default 720)\n"
        "  --allow-missing-scene   Allow opening an initially nonexistent scene path (enforces MustBeAbsent on first save)\n"
        "  --nextgen               Enable Next-Gen rendering inside the editor viewport\n"
        "  --plugin <path>         Load a Stratum plugin shared library (repeatable)\n"
        "  -h, --help              Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_bench_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s bench [options]\n"
        "  --scene <empty|dense|physics|nextgen|all>   Workload to run (default: all)\n"
        "  --frames <N>                                Timed frames per scene (default: 300)\n"
        "  --warmup <W>                                Warmup frames per scene (default: 60)\n"
        "  --width <W>                                 Render width (default: 1280)\n"
        "  --height <H>                                Render height (default: 720)\n"
        "  --gpu <sel>                                 Vulkan GPU selector (0, 1, nvidia, amd, discrete, integrated, name)\n"
        "  --json [path]                               Emit JSON report to stdout or write to <path>\n"
        "  --write-report <path>                       Write hardware budget / benchmark JSON report to <path>\n"
        "  --check-budget                              Enforce hardware-specific regression budgets (non-zero on violation)\n"
        "  --budget-dir <dir>                          Directory of hardware budget JSON profiles (implies --check-budget)\n"
        "  --budget-file <path>                        Explicit hardware budget JSON profile file (implies --check-budget)\n"
        "  --save-baseline <path>                      Save performance baseline JSON to <path>\n"
        "  --baseline <path>                           Compare run against baseline JSON\n"
        "  --max-frame-ratio <R>                       Max frame/CPU/physics ratio (default: 1.25)\n"
        "  --max-mem-ratio <R>                         Max RSS/VRAM ratio (default: 1.25)\n"
        "  --max-regression-pct <P>                    Max regression percent for frame & mem\n"
        "  -h, --help                                  Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}
#endif

void print_visual_test_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s visual-test --manifest <manifest.json> [options]\n"
        "  --manifest <path>       Golden visual manifest JSON path (also accepts positional path)\n"
        "  --case <name>           Run only the single named case from the manifest\n"
        "  --update-golden         Write rendered frames back to the manifest golden paths\n"
        "  --diff-dir <dir>        Write actual, side-by-side diff, and heatmap PPMs into <dir>\n"
        "  --backend <name>        auto|vulkan|opengl|software (default: auto)\n"
        "  --gpu <sel>             Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --upscaler <mode>       Override temporal upscaler: off|auto|native_tsr|dlss|fsr|xess\n"
        "  --upscaler-quality <p>  Override quality: native_aa|ultra_quality|quality|balanced|performance|ultra_performance\n"
        "  --upscaler-sharpness <v> Override sharpening strength in [0.0, 1.0]\n"
        "  --sync-validation       Enable Vulkan VK_EXT_validation_features Synchronization Validation\n"
        "  --best-practices        Enable Vulkan Best-Practices validation checks\n"
        "  --gpu-assisted          Enable Vulkan GPU-Assisted validation checks\n"
        "  --allow-vuid <vuid>     Allowlist a known benign Vulkan VUID pattern (repeatable)\n"
        "  --amplify <N>           Diff heatmap amplification factor (default: 4)\n"
        "  --json <path|->         Write JSON report to <path>, or '-' for stdout\n"
        "  --plugin <path>         Load Stratum plugin shared library (repeatable)\n"
        "  --no-auto-plugins       Disable automatic sibling project plugin discovery\n"
        "  -h, --help              Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_soak_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s soak --scene <scene.stscene> [options]\n"
        "  --scene <path>                   Scene .stscene file to soak (also accepts positional path)\n"
        "  --partition <path>               Optional .stpartition manifest (auto-discovered if present)\n"
        "  --frames <N>                     Total frames to execute (default: 600)\n"
        "  --warmup <W>                     Warmup frames before stability sampling (default: 150)\n"
        "  --sample-interval <S>            Memory/VRAM sample cadence in frames (default: 25)\n"
        "  --width <W>                      Offscreen render width (default: 320)\n"
        "  --height <H>                     Offscreen render height (default: 180)\n"
        "  --backend <name>                 auto|vulkan|opengl|software (default: auto)\n"
        "  --p3-all                         Enable full P3 GPU stack (DDGI+VGeo+VT+RT+Upscale+Cloth/Hair+Clouds)\n"
        "  --max-rss-growth-mb <M>          Max post-warmup RSS growth in MiB (default: 32.0). On a hardware GPU\n"
        "                                   this judges the engine's own heap, apart from the driver\n"
        "  --max-rss-slope-kb-per-1k <K>    Max post-warmup RSS slope in KiB/1k frames (default: 4096.0)\n"
        "  --max-tracked-growth-kb <K>      Max post-warmup tracked memory growth in KiB (default: 256.0)\n"
        "  --max-tag-growth-kb <K>          Max per-MemoryTag growth in KiB (default: 256.0)\n"
        "  --max-vram-growth-mb <M>         Max post-warmup GPU VRAM growth in MiB (default: 16.0)\n"
        "  --json [path|-]                  Write JSON stability report to <path>, or stdout when omitted/'-'\n"
        "  --output-report <path>           Write gameplay soak JSON report to <path>\n"
        "  --gameplay-soak                  Run multi-hour realistic multi-system gameplay stability soak\n"
        "  --hours <H>                      Simulated gameplay hours @ 60 Hz (default: 4.0 = 864,000 ticks)\n"
        "  --minutes <M>                    The same duration in minutes\n"
        "  --real-time                      Play at real speed: 60 ticks per second of wall-clock time, every tick\n"
        "                                   rendered (default size 1280x720; --render-every 2 for 30 pictures per\n"
        "                                   second). Hours and minutes are then real ones\n"
        "                                   (default: 30 minutes). Ctrl+C ends the run and keeps its report\n"
        "  --max-late-frame-pct <P>         Max frames that miss their deadline, or take the GPU longer than one\n"
        "                                   frame, in a real-time run (default: 1.0)\n"
        "  --max-longest-frame-ms <M>       Longest single frame allowed in a real-time run (default: 250)\n"
        "  --max-rss-growth-mib-per-hour <M> Max memory growth in the second half of a real-time run (default: 16)\n"
        "  --ticks <N>                      Explicit tick count override for gameplay soak\n"
        "  --warmup-ticks <W>               Warmup ticks before steady-state drift window\n"
        "  --sample-interval-ticks <S>      Telemetry sample interval in ticks\n"
        "  --gpu <0|1|sel>                  Gameplay soak: 0 = off, 1 = on (which GPU: --gpu-device);\n"
        "                                   scene soak: Vulkan device selector\n"
        "  --gpu-device <sel>               Explicit Vulkan GPU device selector (0, 1, discrete, integrated)\n"
        "  --max-rss-drift-mib <M>          Max steady-state early-vs-late RSS drift MiB (default: 32.0). On a\n"
        "                                   hardware GPU this judges the engine's own heap, apart from the driver\n"
        "  --max-driver-rss-drift-mib <M>   Max growth of the GPU driver's memory in this process (default: 192).\n"
        "                                   Driver memory that grows during the whole run has the engine's limit\n"
        "  --max-tracked-drift-mib <M>      Max steady-state tracked memory drift MiB (default: 1.0)\n"
        "  --max-vram-drift-mib <M>         Max steady-state VRAM drift MiB (default: 16.0)\n"
        "  --max-vram-fragmentation-pct <P> Max GPU allocator fragmentation %% (default: 35.0)\n"
        "  --max-p99-ratio <R>              Max late/early P99 tick-time ratio (default: 2.5)\n"
        "  --save-cycles <N>                Number of DET2 save+reload checkpoints (default: 16)\n"
        "  --render-every <N>               Render every N ticks in GPU/software gameplay soak (default: 60)\n"
        "  --catastrophic-rss-limit-mib <M> Immediate abort threshold in MiB (default: 4096)\n"
        "  --streaming-stress               Run large-world async streaming & residency stress mode (no --scene needed)\n"
        "  --grid <N>                       Streaming stress grid dimension N (NxN cells, default: 8)\n"
        "  --budget-mb <M>                  Streaming stress CPU+GPU residency hard budget in MiB (default: 10)\n"
        "  --teleports <K>                  Streaming stress cross-map teleport count (default: 12)\n"
        "  --work-dir <dir>                 Parent directory for temporary streaming stress world (cleaned on exit)\n"
        "  --plugin <path>                  Load Stratum plugin shared library (repeatable)\n"
        "  --no-auto-plugins                Disable automatic sibling project plugin discovery\n"
        "  -h, --help                       Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_server_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s server [options]\n"
        "  --port <P>             UDP bind port (default: 0 ephemeral in UDP mode, 7777 in loopback mode)\n"
        "  --udp                  Force live UdpTransport socket mode\n"
        "  --shards <N>           Number of spatial server shards (1..64, default: 2)\n"
        "  --max-clients <N>      Maximum concurrent clients (default: 256)\n"
        "  --tick-rate <Hz>       Simulation tick rate in Hz (default: 20)\n"
        "  --ticks <N>            Authoritative ticks to execute before clean shutdown (default: 60)\n"
        "  --scene <path>         Optional .stscene file to seed replicated world entities\n"
        "  --loopback-bots <N>    Spawn N simulated loopback clients exercising handoffs & lag-comp\n"
        "  --budget-kbps <K>      Per-client bandwidth budget cap in kbps (default: 64)\n"
        "  --packet-loss <R>      Simulated packet loss ratio in [0..0.5] (default: 0)\n"
        "  --net-profile <name>   Network impairment preset: none|lan|wifi|mobile_4g|hostile|blackout_3s\n"
        "  --latency-ms <M>       One-way base latency in ms\n"
        "  --jitter-ms <J>        Jitter scale/stddev in ms\n"
        "  --burst-loss <R>       Gilbert-Elliott steady-state burst loss ratio [0..0.5]\n"
        "  --reorder-rate <R>     Packet reorder probability [0..0.5]\n"
        "  --dup-rate <R>         Packet duplication probability [0..0.5]\n"
        "  --bw-kbps <K>          Token-bucket link bandwidth cap in kbps (0 = unlimited)\n"
        "  --mtu <bytes>          MTU drop guard in bytes (0 = unlimited)\n"
        "  --blackout-ms <M>      Scheduled blackout duration in ms\n"
        "  --seed <u64>           Deterministic RNG seed for network impairment\n"
        "  --json                 Output structured JSON summary to stdout\n"
        "  -h, --help             Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_net_test_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s net-test [options]\n"
        "  --scale-load           Run large-scale multiplayer load, AOI, churn, blackout & lag-comp harness\n"
        "  --profile <name>       Impairment preset: clean|none|lan|wifi|mobile|mobile_4g|hostile|blackout|blackout_3s\n"
        "  --net-profile <name>   Alias for --profile\n"
        "  --clients <N>          Number of concurrent clients (1..16 default mode, 1..256 scale-load mode)\n"
        "  --entities <E>         Ambient world entities in scale-load mode (0..4096, default: 200)\n"
        "  --ticks <T>            Authoritative server ticks in scale-load mode (20..5000, default: 180)\n"
        "  --churn                Enable rolling connect/disconnect/timeout/blackout/reconnect churn (scale-load)\n"
        "  --no-churn             Disable rolling churn in scale-load mode\n"
        "  --udp                  Use real OS UDP loopback sockets (scale-load)\n"
        "  --loopback             Use deterministic in-process loopback transport (scale-load default)\n"
        "  --max-tick-p99-ms <M>  Fail if server tick P99 exceeds M ms (default: 25.0)\n"
        "  --max-bw-kbps <K>      Per-client bandwidth cap in kbps (default: 64.0)\n"
        "  --duration-ms <M>      Test duration in ms for basic live UDP mode (default: 1800)\n"
        "  --latency-ms <M>       Override one-way base latency in ms\n"
        "  --jitter-ms <J>        Override jitter scale/stddev in ms\n"
        "  --burst-loss <R>       Override Gilbert-Elliott burst loss ratio [0..0.5]\n"
        "  --reorder-rate <R>     Override reorder probability [0..0.5]\n"
        "  --dup-rate <R>         Override duplication probability [0..0.5]\n"
        "  --bw-kbps <K>          Override token-bucket link bandwidth cap in kbps\n"
        "  --mtu <bytes>          Override MTU drop guard in bytes\n"
        "  --blackout-ms <M>      Override scheduled blackout duration in ms\n"
        "  --seed <u64>           Deterministic RNG seed\n"
        "  --json                 Output structured JSON report to stdout (logs redirected to stderr)\n"
        "  -h, --help             Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

bool parse_u32(std::string_view sv, uint32_t& out) noexcept {
    if (sv.empty()) {
        return false;
    }
    uint32_t val = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
        return false;
    }
    out = val;
    return true;
}

bool parse_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) {
        return false;
    }
    uint64_t val = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
        return false;
    }
    out = val;
    return true;
}

bool parse_f64(std::string_view sv, double& out) noexcept {
    if (sv.empty()) {
        return false;
    }
    std::string tmp(sv);
    char* end = nullptr;
    const double val = std::strtod(tmp.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

bool is_authoring_command(std::string_view cmd) noexcept {
    return cmd == "init" || cmd == "inspect" || cmd == "add" ||
           cmd == "set" || cmd == "remove" || cmd == "validate" ||
           cmd == "build" || cmd == "package" || cmd == "cook" || cmd == "assets" ||
           cmd == "import" || cmd == "export" || cmd == "partition" ||
           cmd == "plugin" || cmd == "deploy";
}

std::vector<std::filesystem::path> discover_bundle_plugins(
    const std::filesystem::path& scene_path,
    const std::vector<std::filesystem::path>& existing_plugins) {
    std::vector<std::filesystem::path> result = existing_plugins;
    if (scene_path.empty()) {
        return result;
    }
    std::error_code ec;
    const std::filesystem::path abs_scene = std::filesystem::weakly_canonical(scene_path, ec);
    const std::filesystem::path sdir = (!ec ? abs_scene : scene_path).parent_path();
    const std::string ext(stratum::core::os_shared_library_extension());

    auto scan_dir = [&](const std::filesystem::path& dir) {
        std::error_code lec;
        if (dir.empty() || !std::filesystem::is_directory(dir, lec) || lec) {
            return;
        }
        std::vector<std::filesystem::path> hits;
        for (const auto& entry : std::filesystem::directory_iterator(dir, lec)) {
            if (lec) break;
            std::error_code fec;
            if (entry.is_regular_file(fec) && !fec && entry.path().extension() == ext) {
                hits.push_back(entry.path());
            }
        }
        std::sort(hits.begin(), hits.end());
        for (const auto& h : hits) {
            const auto fname = h.filename();
            const bool dup = std::any_of(result.begin(), result.end(), [&](const std::filesystem::path& ex) {
                return ex == h || ex.filename() == fname;
            });
            if (!dup) {
                result.push_back(h);
            }
        }
    };

    scan_dir(sdir / "plugins");
    if (sdir.filename() == "scenes" && sdir.has_parent_path()) {
        scan_dir(sdir.parent_path() / "plugins");
    }
    return result;
}

int cmd_run_scene(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path scene_path;
    bool headless = false;
    bool frames_specified = false;
    bool nextgen = false;
    bool upscaler_specified = false;
    bool upscaler_enabled = false;
    stratum::render::UpscalerBackend upscaler_backend = stratum::render::UpscalerBackend::Auto;
    stratum::render::UpscalerQuality upscaler_quality = stratum::render::UpscalerQuality::Quality;
    bool upscaler_quality_specified = false;
    float upscaler_sharpness = 0.35f;
    bool upscaler_sharpness_specified = false;
    uint32_t frames = 0;
    uint32_t sim_ticks = 0;
    bool sim_ticks_specified = false;
    uint32_t fps = 0;
    bool fps_specified = false;
    uint32_t width = 1280;
    uint32_t height = 720;
    stratum::rhi::RhiBackendKind backend = stratum::rhi::RhiBackendKind::Auto;
    stratum::rhi::VkDeviceSelection gpu_selection{};
    std::filesystem::path dump_ppm_path;
    std::filesystem::path dump_png_path;
    std::filesystem::path record_replay_path;
    std::filesystem::path playback_replay_path;
    bool verify_replay = false;
    bool fixed_dt_specified = false;
    double fixed_dt = stratum::runtime::SimulationClock::kDefaultFixedDt;
    bool seed_specified = false;
    uint64_t rng_seed = 0ULL;
    bool no_auto_plugins = false;
    std::vector<std::filesystem::path> plugin_paths = global_plugins;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_run_usage(stdout, argv0);
            return 0;
        } else if (arg == "--headless") {
            headless = true;
        } else if (arg == "--nextgen") {
            nextgen = true;
        } else if (arg == "--upscaler") {
            const char* v = need_val(arg);
            if (!v || !stratum::render::parse_upscaler_cli_option(v, upscaler_enabled, upscaler_backend)) {
                std::fprintf(stderr, "Invalid --upscaler value (expected off|auto|native_tsr|dlss|fsr|xess)\n");
                return 2;
            }
            upscaler_specified = true;
            if (upscaler_enabled) {
                nextgen = true;
            }
        } else if (arg == "--upscaler-quality") {
            const char* v = need_val(arg);
            if (!v || !stratum::render::parse_upscaler_quality(v, upscaler_quality)) {
                std::fprintf(stderr, "Invalid --upscaler-quality value (expected native_aa|ultra_quality|quality|balanced|performance|ultra_performance)\n");
                return 2;
            }
            upscaler_quality_specified = true;
        } else if (arg == "--upscaler-sharpness") {
            const char* v = need_val(arg);
            if (!v) return 2;
            char* endp = nullptr;
            const double parsed = std::strtod(v, &endp);
            if (endp == v || *endp != '\0' || !std::isfinite(parsed) || parsed < 0.0 || parsed > 1.0) {
                std::fprintf(stderr, "Invalid --upscaler-sharpness value (expected 0.0..1.0)\n");
                return 2;
            }
            upscaler_sharpness = static_cast<float>(parsed);
            upscaler_sharpness_specified = true;
        } else if (arg == "--frames") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, frames)) {
                std::fprintf(stderr, "Invalid --frames value\n");
                return 2;
            }
            frames_specified = true;
        } else if (arg == "--sim-ticks") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, sim_ticks)) {
                std::fprintf(stderr, "Invalid --sim-ticks value\n");
                return 2;
            }
            sim_ticks_specified = true;
        } else if (arg == "--fps") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, fps) || fps == 0u || fps > 240u) {
                std::fprintf(stderr, "Invalid --fps value (expected 1..240)\n");
                return 2;
            }
            fps_specified = true;
        } else if (arg == "--dump-ppm") {
            const char* v = need_val(arg);
            if (!v) return 2;
            dump_ppm_path = v;
        } else if (arg == "--dump-png") {
            const char* v = need_val(arg);
            if (!v) return 2;
            dump_png_path = v;
        } else if (arg == "--record-replay" || arg == "--replay-out") {
            const char* v = need_val(arg);
            if (!v) return 2;
            record_replay_path = v;
        } else if (arg == "--playback-replay" || arg == "--replay-in") {
            const char* v = need_val(arg);
            if (!v) return 2;
            playback_replay_path = v;
        } else if (arg == "--verify-replay") {
            verify_replay = true;
        } else if (arg == "--fixed-dt") {
            const char* v = need_val(arg);
            if (!v) return 2;
            char* endp = nullptr;
            const double parsed = std::strtod(v, &endp);
            if (endp == v || *endp != '\0' || !std::isfinite(parsed) ||
                parsed < stratum::runtime::SimulationClock::kMinFixedDt ||
                parsed > stratum::runtime::SimulationClock::kMaxFixedDt) {
                std::fprintf(stderr, "Invalid --fixed-dt value\n");
                return 2;
            }
            fixed_dt = parsed;
            fixed_dt_specified = true;
        } else if (arg == "--seed") {
            const char* v = need_val(arg);
            if (!v) return 2;
            char* endp = nullptr;
            const unsigned long long parsed = std::strtoull(v, &endp, 0);
            if (endp == v || *endp != '\0') {
                std::fprintf(stderr, "Invalid --seed value\n");
                return 2;
            }
            rng_seed = static_cast<uint64_t>(parsed);
            seed_specified = true;
        } else if (arg == "--width") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, width) || width == 0) {
                std::fprintf(stderr, "Invalid --width value\n");
                return 2;
            }
        } else if (arg == "--height") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, height) || height == 0) {
                std::fprintf(stderr, "Invalid --height value\n");
                return 2;
            }
        } else if (arg == "--backend") {
            const char* v = need_val(arg);
            if (!v || !stratum::rhi::parse_rhi_backend(v, backend)) {
                std::fprintf(stderr, "Invalid --backend value (expected auto|vulkan|opengl|d3d12|metal|software)\n");
                return 2;
            }
        } else if (arg == "--gpu") {
            const char* v = need_val(arg);
            if (!v) return 2;
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                std::fprintf(stderr, "Invalid --gpu selector '%s': %s\n", v, parsed.error().message.c_str());
                return 2;
            }
            gpu_selection = *parsed;
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            plugin_paths.emplace_back(v);
        } else if (arg == "--no-auto-plugins") {
            no_auto_plugins = true;
        } else if (!arg.empty() && arg.front() == '-') {
            std::fprintf(stderr, "Unknown option for run: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_run_usage(stderr, argv0);
            return 2;
        } else if (scene_path.empty()) {
            scene_path = arg;
        } else {
            std::fprintf(stderr, "Unexpected positional argument: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    if (scene_path.empty()) {
        std::fprintf(stderr, "run requires <scene.stscene>\n");
        print_run_usage(stderr, argv0);
        return 2;
    }

    if (!record_replay_path.empty() && !playback_replay_path.empty()) {
        std::fprintf(stderr, "Cannot use --record-replay and --playback-replay simultaneously\n");
        return 2;
    }
    if (verify_replay && playback_replay_path.empty()) {
        std::fprintf(stderr, "--verify-replay requires --playback-replay <path>\n");
        return 2;
    }

    stratum::runtime::ReplayPlayer replay_player;
    stratum::runtime::ReplayRecorder replay_recorder;
    if (!playback_replay_path.empty()) {
        if (auto st = replay_player.load(playback_replay_path); !st) {
            std::fprintf(stderr, "Failed to load replay '%s': %s\n",
                         playback_replay_path.string().c_str(), st.error().message.c_str());
            return 1;
        }
        if (!fixed_dt_specified) {
            const double rep_dt = replay_player.data().header.fixed_dt;
            if (std::isfinite(rep_dt) &&
                rep_dt >= stratum::runtime::SimulationClock::kMinFixedDt &&
                rep_dt <= stratum::runtime::SimulationClock::kMaxFixedDt) {
                fixed_dt = rep_dt;
            }
        }
        if (!seed_specified) {
            rng_seed = replay_player.data().header.seed;
        }
    }

    const bool use_tick_budget = sim_ticks_specified || (replay_player.is_loaded() && !frames_specified);
    const uint64_t target_ticks = sim_ticks_specified
        ? static_cast<uint64_t>(sim_ticks)
        : (replay_player.is_loaded() ? static_cast<uint64_t>(replay_player.data().header.tick_count) : 0ULL);

    if (headless && !frames_specified && !use_tick_budget) {
        frames = 60u;
    }
    const bool has_frame_limit = frames_specified || (headless && !use_tick_budget);

    if (!no_auto_plugins) {
        plugin_paths = discover_bundle_plugins(scene_path, plugin_paths);
    }

    int exit_code = 0;
    uint32_t entity_count = 0;
    uint32_t executed_frames = 0;
    uint64_t executed_fixed_ticks = 0ULL;
    double avg_frame_ms = 0.0;
    double gpu_ms = 0.0;
    double vram_mb = 0.0;
    std::string scene_name;
    bool replay_verified = !replay_player.is_loaded();
    uint32_t replay_checkpoints = 0;

#if defined(STRATUM_NO_VULKAN)
    (void)nextgen;
    (void)upscaler_specified;
    (void)upscaler_enabled;
    (void)upscaler_backend;
    (void)upscaler_quality;
    (void)upscaler_quality_specified;
    (void)upscaler_sharpness;
    (void)upscaler_sharpness_specified;
    if (!gpu_selection.is_empty()) {
        std::fprintf(stderr, "Vulkan GPU selector '--gpu %s' is unavailable in CPU-only build\n",
                     gpu_selection.describe().c_str());
        return 2;
    }
    if (backend != stratum::rhi::RhiBackendKind::Auto &&
        backend != stratum::rhi::RhiBackendKind::Software) {
        std::fprintf(stderr,
                     "CPU-only build only supports '--backend software' or '--backend auto' (requested '%.*s')\n",
                     static_cast<int>(stratum::rhi::to_string(backend).size()),
                     stratum::rhi::to_string(backend).data());
        return 2;
    }
    {
        stratum::runtime::SimulationSession sim;
        stratum::runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_animation = true;
        scfg.enable_scripts = true;
        scfg.clock.fixed_dt = fixed_dt;
        scfg.rng_seed = rng_seed;
        scfg.scene_path = scene_path;
        scfg.plugin_paths = plugin_paths;

        if (auto st = sim.init(scfg); !st) {
            std::fprintf(stderr, "Failed to run scene '%s': %s\n",
                         scene_path.string().c_str(), st.error().message.c_str());
            return 1;
        }

        if (!record_replay_path.empty()) {
            if (auto st = sim.start_replay_recording(&replay_recorder, 1u); !st) {
                std::fprintf(stderr, "Failed to start replay recording: %s\n", st.error().message.c_str());
                sim.shutdown();
                return 1;
            }
        } else if (replay_player.is_loaded()) {
            if (auto st = sim.start_replay_playback(&replay_player); !st) {
                std::fprintf(stderr, "Replay header validation FAILED: %s\n", st.error().message.c_str());
                sim.shutdown();
                return 1;
            }
        }

        stratum::rhi::SoftwareRhiBackend sw_rhi;
        stratum::rhi::RhiDeviceConfig sw_cfg{};
        sw_cfg.preferred_backend = stratum::rhi::RhiBackendKind::Software;
        sw_cfg.headless = true;
        sw_cfg.width = width;
        sw_cfg.height = height;
        sw_cfg.shadow_map_size = 256u;
        if (auto st = sw_rhi.init(sw_cfg); !st) {
            std::fprintf(stderr, "Software RHI init failed: %s\n", st.error().message.c_str());
            sim.shutdown();
            return 1;
        }

        scene_name = sim.scene_doc().name;
        entity_count = static_cast<uint32_t>(sim.entity_map().entities.size());
        const float step_dt = fps_specified
            ? (1.0f / static_cast<float>(fps))
            : sim.clock().fixed_dt_f32();
        if (use_tick_budget) {
            sim.set_target_tick(target_ticks);
        }
        const uint64_t frames_per_tick = fps_specified
            ? std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::ceil(static_cast<double>(fps) * sim.clock().fixed_dt())) + 1ULL)
            : 2ULL;
        const uint64_t cap_u64 = (target_ticks > (UINT64_MAX - 64ULL) / frames_per_tick)
            ? static_cast<uint64_t>(UINT32_MAX)
            : std::min<uint64_t>(static_cast<uint64_t>(UINT32_MAX),
                                 std::max<uint64_t>(1ULL, target_ticks) * frames_per_tick + 64ULL);
        const uint32_t max_frame_cap = has_frame_limit ? frames : static_cast<uint32_t>(cap_u64);

        const auto loop_start = std::chrono::steady_clock::now();
        for (uint32_t f = 0u; f < max_frame_cap; ++f) {
            if (use_tick_budget && sim.target_tick_reached()) {
                break;
            }
            if (auto sres = sim.step_frame_simulation(step_dt); !sres) {
                std::fprintf(stderr, "Simulation step failed: %s\n", sres.error().message.c_str());
                exit_code = 1;
                break;
            }
            ++executed_frames;
            const bool done_now = (use_tick_budget && sim.target_tick_reached()) || (f + 1u == max_frame_cap);
            if (done_now || (f % 10u) == 0u) {
                if (auto rres = sw_rhi.render_world(sim.world(), sim.assets()); !rres) {
                    std::fprintf(stderr, "Software RHI render failed: %s\n", rres.error().message.c_str());
                    exit_code = 1;
                    break;
                }
            }
            if (use_tick_budget && sim.target_tick_reached()) {
                break;
            }
        }
        executed_fixed_ticks = sim.clock().fixed_tick();
        const auto loop_end = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(loop_end - loop_start).count();
        avg_frame_ms = executed_frames > 0u ? (total_ms / static_cast<double>(executed_frames)) : 0.0;

        if (exit_code == 0 && !record_replay_path.empty()) {
            replay_recorder.finish();
            if (auto st = replay_recorder.save(record_replay_path); !st) {
                std::fprintf(stderr, "Failed to save replay '%s': %s\n",
                             record_replay_path.string().c_str(), st.error().message.c_str());
                exit_code = 1;
            }
            replay_checkpoints = static_cast<uint32_t>(replay_recorder.data().checkpoints.size());
        }

        if (exit_code == 0 && replay_player.is_loaded()) {
            (void)verify_replay;
            auto vst = sim.verify_active_replay_complete(false);
            const auto& vr = replay_player.verify_result();
            replay_checkpoints = vr.checkpoints_checked;
            replay_verified = vst.has_value() && vr.verified;
            if (!replay_verified) {
                std::fprintf(stderr, "Replay verification FAILED: %s\n",
                             vst ? vr.mismatch_reason.c_str() : vst.error().message.c_str());
                exit_code = 1;
            }
        }

        if (exit_code == 0 && !dump_ppm_path.empty()) {
            if (executed_frames == 0u) {
                (void)sw_rhi.render_world(sim.world(), sim.assets());
            }
            if (auto st = sw_rhi.dump_ppm(dump_ppm_path); !st) {
                std::fprintf(stderr, "Failed to dump PPM '%s': %s\n",
                             dump_ppm_path.string().c_str(), st.error().message.c_str());
                exit_code = 1;
            }
        }
        if (exit_code == 0 && !dump_png_path.empty()) {
            if (executed_frames == 0u) {
                (void)sw_rhi.render_world(sim.world(), sim.assets());
            }
            std::vector<uint8_t> rgba8;
            uint32_t out_w = 0u;
            uint32_t out_h = 0u;
            if (auto st = sw_rhi.readback_rgba8(rgba8, out_w, out_h); !st) {
                std::fprintf(stderr, "Failed reading back frame for PNG '%s': %s\n",
                             dump_png_path.string().c_str(), st.error().message.c_str());
                exit_code = 1;
            } else {
                stratum::assets::TextureData tex{};
                tex.width = out_w;
                tex.height = out_h;
                tex.mip_levels = 1u;
                tex.srgb = true;
                tex.format = stratum::assets::TextureFormat::RGBA8;
                tex.rgba8 = std::move(rgba8);
                if (auto pst = stratum::assets::save_png(dump_png_path, tex); !pst) {
                    std::fprintf(stderr, "Failed to dump PNG '%s': %s\n",
                                 dump_png_path.string().c_str(), pst.error().message.c_str());
                    exit_code = 1;
                }
            }
        }

        sw_rhi.shutdown();
        sim.shutdown();
    }
#else
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.backend = backend;
        cfg.device_selection = gpu_selection;
        cfg.headless = headless;
        cfg.enable_renderer = true;
        cfg.width = width;
        cfg.height = height;
        cfg.resizable = true;
        cfg.enable_validation = false;
        cfg.nextgen = nextgen;
        if (upscaler_specified) {
            cfg.enable_upscaling = upscaler_enabled;
            cfg.upscaler_backend = upscaler_backend;
            if (upscaler_enabled) {
                cfg.nextgen = true;
            }
        } else if (upscaler_quality_specified || upscaler_sharpness_specified) {
            cfg.enable_upscaling = true;
            cfg.upscaler_backend = stratum::render::UpscalerBackend::Auto;
            cfg.nextgen = true;
        }
        if (upscaler_quality_specified) {
            cfg.upscaler_quality = upscaler_quality;
        }
        if (upscaler_sharpness_specified) {
            cfg.upscaler_sharpness = upscaler_sharpness;
        }
        cfg.enable_audio = false; // auto-enabled if scene has audio or script bindings
        cfg.enable_animation = true;
        cfg.enable_scripts = true;
        cfg.quit_on_escape = true;
        cfg.clock.fixed_dt = fixed_dt;
        cfg.rng_seed = rng_seed;
        cfg.max_frames = has_frame_limit ? frames : 0u;
        cfg.scene_path = scene_path;
        cfg.plugin_paths = plugin_paths;

        if (auto st = rt.init(cfg); !st) {
            std::fprintf(stderr, "Failed to run scene '%s': %s\n",
                         scene_path.string().c_str(), st.error().message.c_str());
            return 1;
        }

        if (!record_replay_path.empty()) {
            if (auto st = rt.start_replay_recording(&replay_recorder, 1u); !st) {
                std::fprintf(stderr, "Failed to start replay recording: %s\n",
                             st.error().message.c_str());
                rt.shutdown();
                return 1;
            }
        } else if (replay_player.is_loaded()) {
            if (auto st = rt.start_replay_playback(&replay_player); !st) {
                std::fprintf(stderr, "Replay header validation FAILED: %s\n",
                             st.error().message.c_str());
                rt.shutdown();
                return 1;
            }
        }

        scene_name = rt.scene_doc().name;
        entity_count = static_cast<uint32_t>(rt.entity_map().entities.size());

        if (use_tick_budget) {
            rt.set_target_tick(target_ticks);
        }

        const auto loop_start = std::chrono::steady_clock::now();
        if (fps_specified || use_tick_budget) {
            const float step_dt = fps_specified
                ? (1.0f / static_cast<float>(fps))
                : rt.clock().fixed_dt_f32();
            const uint64_t frames_per_tick = fps_specified
                ? std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::ceil(static_cast<double>(fps) * rt.clock().fixed_dt())) + 1ULL)
                : 2ULL;
            const uint64_t cap_u64 = (target_ticks > (UINT64_MAX - 64ULL) / frames_per_tick)
                ? static_cast<uint64_t>(UINT32_MAX)
                : std::min<uint64_t>(static_cast<uint64_t>(UINT32_MAX),
                                     std::max<uint64_t>(1ULL, target_ticks) * frames_per_tick + 64ULL);
            const uint32_t max_frame_cap = has_frame_limit ? frames : static_cast<uint32_t>(cap_u64);
            for (uint32_t f = 0u; f < max_frame_cap && !rt.quit_requested(); ++f) {
                if (!headless && rt.window().is_initialized() && rt.window().should_close()) {
                    break;
                }
                if (use_tick_budget && rt.target_tick_reached()) {
                    break;
                }
                if (auto sres = rt.step_frame(step_dt); !sres) {
                    std::fprintf(stderr, "Runtime execution failed: %s\n", sres.error().message.c_str());
                    exit_code = 1;
                    break;
                }
                if (use_tick_budget && rt.target_tick_reached()) {
                    break;
                }
            }
        } else if (!has_frame_limit || frames > 0) {
            if (auto st = rt.run(); !st) {
                std::fprintf(stderr, "Runtime execution failed: %s\n", st.error().message.c_str());
                exit_code = 1;
            }
        }
        const auto loop_end = std::chrono::steady_clock::now();

        executed_frames = static_cast<uint32_t>(rt.clock().render_frame());
        executed_fixed_ticks = rt.clock().fixed_tick();
        const double total_ms = std::chrono::duration<double, std::milli>(loop_end - loop_start).count();
        avg_frame_ms = executed_frames > 0 ? (total_ms / static_cast<double>(executed_frames)) : 0.0;

        if (exit_code == 0 && !record_replay_path.empty()) {
            replay_recorder.finish();
            if (auto st = replay_recorder.save(record_replay_path); !st) {
                std::fprintf(stderr, "Failed to save replay '%s': %s\n",
                             record_replay_path.string().c_str(), st.error().message.c_str());
                exit_code = 1;
            }
            replay_checkpoints = static_cast<uint32_t>(replay_recorder.data().checkpoints.size());
        }

        if (exit_code == 0 && replay_player.is_loaded()) {
            (void)verify_replay;
            auto vst = rt.verify_active_replay_complete(false);
            const auto& vr = replay_player.verify_result();
            replay_checkpoints = vr.checkpoints_checked;
            replay_verified = vst.has_value() && vr.verified;
            if (!replay_verified) {
                std::fprintf(stderr,
                             "Replay verification FAILED: %s (checked=%u/%u, missing=%u, "
                             "first_missing_tick=%llu, ticks=%llu/%llu, first_diverging_tick=%llu, "
                             "expected=0x%016llx, actual=0x%016llx)\n",
                             vst ? vr.mismatch_reason.c_str() : vst.error().message.c_str(),
                             vr.checkpoints_checked,
                             vr.expected_checkpoints,
                             vr.missing_checkpoints,
                             static_cast<unsigned long long>(vr.first_missing_tick),
                             static_cast<unsigned long long>(vr.ticks_replayed),
                             static_cast<unsigned long long>(vr.expected_total_ticks),
                             static_cast<unsigned long long>(vr.first_diverging_tick),
                             static_cast<unsigned long long>(vr.expected_hash),
                             static_cast<unsigned long long>(vr.actual_hash));
                exit_code = 1;
            }
        }

        if (exit_code == 0) {
            stratum::render::FrameStats last_stats = rt.last_frame_stats();
            if (executed_frames > 0) {
                if (auto st = rt.flush_and_readback_stats(last_stats); !st) {
                    stratum::log_warn("StratumCLI", "Timestamp readback warning: {}", st.error().message);
                }
            }
            gpu_ms = static_cast<double>(last_stats.total_gpu_ms);

            if (!dump_ppm_path.empty()) {
                if (auto st = rt.dump_ppm(dump_ppm_path); !st) {
                    std::fprintf(stderr, "Failed to dump PPM '%s': %s\n",
                                 dump_ppm_path.string().c_str(), st.error().message.c_str());
                    exit_code = 1;
                }
            }
            if (exit_code == 0 && !dump_png_path.empty()) {
                if (auto st = rt.dump_png(dump_png_path); !st) {
                    std::fprintf(stderr, "Failed to dump PNG '%s': %s\n",
                                 dump_png_path.string().c_str(), st.error().message.c_str());
                    exit_code = 1;
                }
            }

            const stratum::rhi::VramStats vstats = rt.renderer().vram_stats();
            vram_mb = static_cast<double>(vstats.tracked_used_bytes) / (1024.0 * 1024.0);
        }

        rt.shutdown();
    }
#endif

    replay_recorder.clear();
    replay_player.clear();

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0) {
        std::fprintf(stderr, "Memory leak detected after teardown: %llu live bytes remaining\n",
                     static_cast<unsigned long long>(live_bytes));
        exit_code = 1;
    }

    if (exit_code == 0) {
        if (!record_replay_path.empty() || !playback_replay_path.empty()) {
            std::printf("Scene '%s' | entities=%u | frames=%u | fixed_ticks=%llu | avg_ms=%.3f | gpu_ms=%.3f | vram=%.2f MiB | replay_verified=%s | checkpoints=%u | live_bytes=%llu\n",
                        scene_name.c_str(),
                        entity_count,
                        executed_frames,
                        static_cast<unsigned long long>(executed_fixed_ticks),
                        avg_frame_ms,
                        gpu_ms,
                        vram_mb,
                        replay_verified ? "PASS" : "FAIL",
                        replay_checkpoints,
                        static_cast<unsigned long long>(live_bytes));
        } else {
            std::printf("Scene '%s' | entities=%u | frames=%u | fixed_ticks=%llu | avg_ms=%.3f | gpu_ms=%.3f | vram=%.2f MiB | live_bytes=%llu\n",
                        scene_name.c_str(),
                        entity_count,
                        executed_frames,
                        static_cast<unsigned long long>(executed_fixed_ticks),
                        avg_frame_ms,
                        gpu_ms,
                        vram_mb,
                        static_cast<unsigned long long>(live_bytes));
        }
    }

    return exit_code;
}

void print_frame_capture_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s frame-capture <scene.stscene> --out <capture.json> [options]\n"
        "  --out <path>            Output deterministic FrameDebugCapture JSON path (required)\n"
        "  --trace <path>          Optional Chrome Trace / Perfetto JSON export path\n"
        "  --pass-png-dir <dir>    Optional directory to export intermediate pass preview PNGs\n"
        "  --width <W>             Render width in pixels (default 1280)\n"
        "  --height <H>            Render height in pixels (default 720)\n"
        "  --frames <N>            Warmup frames before capturing (default 2)\n"
        "  --backend <name>        Graphics RHI backend: auto|vulkan|opengl|software (default auto)\n"
        "  --gpu <sel>             Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --nextgen               Enable Next-Gen rendering pipeline\n"
        "  --sync-validation       Require Khronos Vulkan Validation Layers + SyncVal\n"
        "  --plugin <path>         Load a Stratum plugin shared library (repeatable)\n"
        "  -h, --help              Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

std::vector<std::filesystem::path> discover_soak_project_plugins(const std::filesystem::path& scene_path);

int cmd_frame_capture(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path scene_path;
    std::filesystem::path out_json_path;
    std::filesystem::path trace_path;
    std::filesystem::path pass_png_dir;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    uint32_t warmup_frames = 2u;
    bool nextgen = false;
    bool sync_validation = false;
    stratum::rhi::RhiBackendKind backend = stratum::rhi::RhiBackendKind::Auto;
    stratum::rhi::VkDeviceSelection device_selection{};
    std::vector<std::filesystem::path> plugin_paths = global_plugins;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_frame_capture_usage(stdout, argv0);
            return 0;
        } else if (arg == "--out") {
            const char* v = need_val(arg);
            if (!v) return 2;
            out_json_path = v;
        } else if (arg == "--trace") {
            const char* v = need_val(arg);
            if (!v) return 2;
            trace_path = v;
        } else if (arg == "--pass-png-dir") {
            const char* v = need_val(arg);
            if (!v) return 2;
            pass_png_dir = v;
        } else if (arg == "--width") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, width) || width == 0u) {
                std::fprintf(stderr, "Invalid --width value\n");
                return 2;
            }
        } else if (arg == "--height") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, height) || height == 0u) {
                std::fprintf(stderr, "Invalid --height value\n");
                return 2;
            }
        } else if (arg == "--frames") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, warmup_frames)) {
                std::fprintf(stderr, "Invalid --frames value\n");
                return 2;
            }
        } else if (arg == "--nextgen") {
            nextgen = true;
        } else if (arg == "--sync-validation") {
            sync_validation = true;
        } else if (arg == "--backend") {
            const char* v = need_val(arg);
            if (!v || !stratum::rhi::parse_rhi_backend(v, backend)) {
                std::fprintf(stderr, "Invalid --backend value (expected auto|vulkan|opengl|d3d12|metal|software)\n");
                return 2;
            }
        } else if (arg == "--gpu") {
            const char* v = need_val(arg);
            if (!v) return 2;
            auto sel = stratum::rhi::parse_vk_device_selection(v);
            if (!sel) {
                std::fprintf(stderr, "Invalid --gpu selector '%s': %s\n", v, sel.error().message.c_str());
                return 2;
            }
            device_selection = *sel;
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            plugin_paths.emplace_back(v);
        } else if (!arg.empty() && arg.front() == '-') {
            std::fprintf(stderr, "Unknown option for frame-capture: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_frame_capture_usage(stderr, argv0);
            return 2;
        } else if (scene_path.empty()) {
            scene_path = arg;
        } else {
            std::fprintf(stderr, "Unexpected positional argument: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    if (scene_path.empty() || out_json_path.empty()) {
        std::fprintf(stderr, "frame-capture requires <scene.stscene> and --out <capture.json>\n");
        print_frame_capture_usage(stderr, argv0);
        return 2;
    }

    int exit_code = 0;
    stratum::core::FrameDebugCapture captured{};
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.backend = backend;
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.width = width;
        cfg.height = height;
        cfg.nextgen = nextgen;
        cfg.device_selection = device_selection;
        cfg.enable_validation = sync_validation;
        cfg.require_validation = sync_validation;
        cfg.enable_sync_validation = sync_validation;
        cfg.enable_audio = false;
        cfg.headless_audio = true;
        cfg.scene_path = scene_path;
        if (plugin_paths.empty()) {
            plugin_paths = discover_soak_project_plugins(scene_path);
        }
        cfg.plugin_paths = plugin_paths;

        if (auto st = rt.init(cfg); !st) {
            std::fprintf(stderr, "frame-capture init failed: %s\n", st.error().message.c_str());
            return 1;
        }

#if !defined(STRATUM_NO_VULKAN)
        const bool is_vulkan = (rt.renderer().active_backend() == stratum::rhi::RhiBackendKind::Vulkan);
#endif

        constexpr float kFixedDt = 1.0f / 60.0f;
        for (uint32_t f = 0u; f < warmup_frames; ++f) {
            if (auto st = rt.step_frame(kFixedDt); !st) {
                std::fprintf(stderr, "frame-capture warmup frame %u failed: %s\n",
                             f, st.error().message.c_str());
                exit_code = 1;
                break;
            }
        }

        if (exit_code == 0) {
            stratum::core::FrameDebugCaptureOptions opts{};
            opts.capture_pass_previews = !pass_png_dir.empty();
            opts.pass_preview_dir = pass_png_dir;
            opts.include_cpu_flame_graph = true;
            opts.include_memory_snapshot = true;
            opts.include_culled_passes = true;

            auto cap_res = rt.capture_frame_debug(opts, kFixedDt);
            if (!cap_res) {
                std::fprintf(stderr, "frame-capture failed: %s\n", cap_res.error().message.c_str());
                exit_code = 1;
            } else {
                captured = std::move(*cap_res);
                if (auto jst = stratum::core::export_frame_debug_capture_json(out_json_path, captured); !jst) {
                    std::fprintf(stderr, "Failed writing capture JSON '%s': %s\n",
                                 out_json_path.string().c_str(), jst.error().message.c_str());
                    exit_code = 1;
                }
                if (exit_code == 0 && !trace_path.empty()) {
                    if (auto tst = stratum::core::export_frame_debug_chrome_trace(trace_path, captured); !tst) {
                        std::fprintf(stderr, "Failed writing Chrome Trace '%s': %s\n",
                                     trace_path.string().c_str(), tst.error().message.c_str());
                        exit_code = 1;
                    }
                }
            }
        }

#if !defined(STRATUM_NO_VULKAN)
        if (sync_validation && is_vulkan) {
            const auto post_cap_vrep = rt.renderer().context().validation_report();
            if (!post_cap_vrep.validation_enabled || !post_cap_vrep.sync_validation_enabled) {
                std::fprintf(stderr,
                             "frame-capture --sync-validation required VVL+SyncVal (vvl=%d sync=%d)\n",
                             post_cap_vrep.validation_enabled ? 1 : 0,
                             post_cap_vrep.sync_validation_enabled ? 1 : 0);
                exit_code = 1;
            } else if (post_cap_vrep.error_count > 0ULL || post_cap_vrep.sync_error_count > 0ULL) {
                std::fprintf(stderr,
                             "frame-capture post-readback VVL/SyncVal failure: errors=%llu sync_errors=%llu (%s)\n",
                             static_cast<unsigned long long>(post_cap_vrep.error_count),
                             static_cast<unsigned long long>(post_cap_vrep.sync_error_count),
                             rt.renderer().context().last_validation_error().c_str());
                exit_code = 1;
            }
        }
#endif

        rt.shutdown();

#if !defined(STRATUM_NO_VULKAN)
        if (sync_validation && is_vulkan) {
            const auto post_td_vrep = rt.renderer().context().validation_report();
            if (!post_td_vrep.validation_enabled || !post_td_vrep.sync_validation_enabled) {
                std::fprintf(stderr,
                             "frame-capture --sync-validation required VVL+SyncVal (post-teardown vvl=%d sync=%d)\n",
                             post_td_vrep.validation_enabled ? 1 : 0,
                             post_td_vrep.sync_validation_enabled ? 1 : 0);
                exit_code = 1;
            } else if (post_td_vrep.error_count > 0ULL || post_td_vrep.sync_error_count > 0ULL) {
                std::fprintf(stderr,
                             "frame-capture post-teardown VVL/SyncVal failure: errors=%llu sync_errors=%llu (%s)\n",
                             static_cast<unsigned long long>(post_td_vrep.error_count),
                             static_cast<unsigned long long>(post_td_vrep.sync_error_count),
                             rt.renderer().context().last_validation_error().c_str());
                exit_code = 1;
            }
        }
#endif
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after frame-capture teardown: %llu live bytes remaining\n",
                     static_cast<unsigned long long>(live_bytes));
        exit_code = 1;
    }

    if (exit_code == 0) {
        size_t active_passes = 0u;
        size_t total_barriers = 0u;
        size_t preview_pngs = 0u;
        for (const auto& p : captured.passes) {
            if (!p.culled) ++active_passes;
            total_barriers += p.barriers.size();
            if (!p.preview_png_path.empty()) ++preview_pngs;
        }
        std::printf("FrameCapture '%s' | backend=%s | gpu='%s' | %ux%u | passes=%zu | barriers=%zu | draws=%u | tris=%llu | gpu_ms=%.3f | cpu_ms=%.3f | previews=%zu | live_bytes=%llu\n",
                    scene_path.filename().string().c_str(),
                    captured.backend.c_str(),
                    captured.gpu_name.c_str(),
                    captured.width,
                    captured.height,
                    active_passes,
                    total_barriers,
                    captured.total_draw_calls,
                    static_cast<unsigned long long>(captured.total_triangles),
                    captured.gpu_frame_ms,
                    captured.cpu_frame_ms,
                    preview_pngs,
                    static_cast<unsigned long long>(live_bytes));
    }
    return exit_code;
}

#if !defined(STRATUM_NO_VULKAN)
int cmd_editor(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path scene_path;
    bool allow_missing_scene = false;
    bool headless = false;
    bool frames_specified = false;
    bool nextgen = false;
    bool open_frame_debugger = false;
    bool open_memory = false;
    bool open_material_editor = false;
    bool open_shader_debug = false;
    std::filesystem::path open_material_path;
    bool open_timeline = false;
    bool open_curve_editor = false;
    std::filesystem::path open_sequence_path;
    float initial_timeline_time_sec = -1.0f;
    uint32_t frames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    stratum::rhi::RhiBackendKind backend = stratum::rhi::RhiBackendKind::Auto;
    std::filesystem::path dump_ppm_path;
    std::filesystem::path dump_png_path;
    std::vector<std::filesystem::path> plugin_paths = global_plugins;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_editor_usage(stdout, argv0);
            return 0;
        } else if (arg == "--headless") {
            headless = true;
        } else if (arg == "--allow-missing-scene") {
            allow_missing_scene = true;
        } else if (arg == "--nextgen") {
            nextgen = true;
        } else if (arg == "--open-frame-debugger") {
            open_frame_debugger = true;
        } else if (arg == "--open-memory") {
            open_memory = true;
        } else if (arg == "--open-material-editor") {
            open_material_editor = true;
        } else if (arg == "--open-shader-debug") {
            open_shader_debug = true;
            open_material_editor = true;
        } else if (arg == "--open-material") {
            const char* v = need_val(arg);
            if (!v) return 2;
            open_material_path = v;
            open_material_editor = true;
        } else if (arg == "--open-timeline") {
            open_timeline = true;
        } else if (arg == "--open-curve-editor") {
            open_curve_editor = true;
            open_timeline = true;
        } else if (arg == "--open-sequence") {
            const char* v = need_val(arg);
            if (!v) return 2;
            open_sequence_path = v;
            open_timeline = true;
        } else if (arg == "--timeline-time") {
            const char* v = need_val(arg);
            double tv = 0.0;
            if (!v || !parse_f64(v, tv) || tv < 0.0) {
                std::fprintf(stderr, "Invalid --timeline-time value\n");
                return 2;
            }
            initial_timeline_time_sec = static_cast<float>(tv);
        } else if (arg == "--frames") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, frames)) {
                std::fprintf(stderr, "Invalid --frames value\n");
                return 2;
            }
            frames_specified = true;
        } else if (arg == "--dump-ppm") {
            const char* v = need_val(arg);
            if (!v) return 2;
            dump_ppm_path = v;
        } else if (arg == "--dump-png") {
            const char* v = need_val(arg);
            if (!v) return 2;
            dump_png_path = v;
        } else if (arg == "--width") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, width) || width == 0) {
                std::fprintf(stderr, "Invalid --width value\n");
                return 2;
            }
        } else if (arg == "--height") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, height) || height == 0) {
                std::fprintf(stderr, "Invalid --height value\n");
                return 2;
            }
        } else if (arg == "--backend") {
            const char* v = need_val(arg);
            if (!v || !stratum::rhi::parse_rhi_backend(v, backend)) {
                std::fprintf(stderr, "Invalid --backend value (expected auto|vulkan|opengl|d3d12|metal|software)\n");
                return 2;
            }
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            plugin_paths.emplace_back(v);
        } else if (!arg.empty() && arg.front() == '-') {
            std::fprintf(stderr, "Unknown option for editor: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_editor_usage(stderr, argv0);
            return 2;
        } else if (scene_path.empty()) {
            scene_path = arg;
        } else {
            std::fprintf(stderr, "Unexpected positional argument: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    if (backend != stratum::rhi::RhiBackendKind::Auto &&
        backend != stratum::rhi::RhiBackendKind::Vulkan) {
        std::fprintf(stderr,
                     "Stratum Editor requires the Vulkan backend (requested '--backend %.*s'); "
                     "use 'stratum run <scene> --backend %.*s' for OpenGL/Software rendering.\n",
                     static_cast<int>(stratum::rhi::to_string(backend).size()),
                     stratum::rhi::to_string(backend).data(),
                     static_cast<int>(stratum::rhi::to_string(backend).size()),
                     stratum::rhi::to_string(backend).data());
        return 2;
    }

    if (headless && !frames_specified) {
        frames = 10;
    }
    const bool has_frame_limit = headless || frames_specified;

    int exit_code = 0;
    std::string scene_name;
    size_t entity_count = 0;
    uint32_t executed_frames = 0;

    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = headless;
        ecfg.width = width;
        ecfg.height = height;
        ecfg.scene_path = scene_path;
        ecfg.allow_missing_scene = allow_missing_scene;
        ecfg.nextgen_rendering = nextgen;
        ecfg.open_frame_debugger = open_frame_debugger;
        ecfg.open_memory_visualizer = open_memory;
        ecfg.open_material_editor = open_material_editor;
        ecfg.open_shader_debug = open_shader_debug;
        ecfg.open_material_path = open_material_path;
        ecfg.open_timeline = open_timeline;
        ecfg.open_curve_editor = open_curve_editor;
        ecfg.open_sequence_path = open_sequence_path;
        ecfg.initial_timeline_time_sec = initial_timeline_time_sec;
        ecfg.poll_disk = !scene_path.empty();
        if (plugin_paths.empty() && !scene_path.empty()) {
            plugin_paths = discover_soak_project_plugins(scene_path);
        }
        ecfg.plugin_paths = plugin_paths;

        if (auto st = app.init(ecfg); !st) {
            std::fprintf(stderr, "Editor init failed: %s\n", st.error().message.c_str());
            return 1;
        }

        scene_name = app.scene_doc().name;
        entity_count = app.scene_doc().entities.size();

        if (has_frame_limit) {
            constexpr float kFixedDt = 1.0f / 60.0f;
            for (uint32_t f = 0; f < frames; ++f) {
                if (!headless && app.input().is_pressed(stratum::platform::ActionId::Quit)) {
                    break;
                }
                auto rres = app.step_frame(kFixedDt);
                if (!rres) {
                    std::fprintf(stderr, "Editor frame %u failed: %s\n",
                                 f, rres.error().message.c_str());
                    exit_code = 1;
                    break;
                }
                ++executed_frames;
            }
        } else {
            if (auto st = app.run(); !st) {
                std::fprintf(stderr, "Editor run failed: %s\n", st.error().message.c_str());
                exit_code = 1;
            }
            executed_frames = static_cast<uint32_t>(app.frame_count());
        }

        if (exit_code == 0 && !dump_ppm_path.empty()) {
            if (auto st = app.dump_ppm(dump_ppm_path); !st) {
                std::fprintf(stderr, "Failed to dump editor PPM '%s': %s\n",
                             dump_ppm_path.string().c_str(), st.error().message.c_str());
                exit_code = 1;
            }
        }
        if (exit_code == 0 && !dump_png_path.empty()) {
            if (auto st = app.dump_png(dump_png_path); !st) {
                std::fprintf(stderr, "Failed to dump editor PNG '%s': %s\n",
                             dump_png_path.string().c_str(), st.error().message.c_str());
                exit_code = 1;
            }
        }

        app.shutdown();
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0) {
        std::fprintf(stderr, "Memory leak detected after editor teardown: %llu live bytes remaining\n",
                     static_cast<unsigned long long>(live_bytes));
        exit_code = 1;
    }

    if (exit_code == 0) {
        std::printf("Editor '%s' | entities=%zu | frames=%u | live_bytes=%llu\n",
                    scene_name.c_str(),
                    entity_count,
                    executed_frames,
                    static_cast<unsigned long long>(live_bytes));
    }
    return exit_code;
}

int cmd_bench(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    stratum::bench::BenchConfig cfg{};
    std::filesystem::path json_path;
    std::filesystem::path write_report_path;
    std::filesystem::path baseline_path;
    std::filesystem::path save_baseline_path;
    std::filesystem::path budget_dir;
    std::filesystem::path budget_file;
    bool json_stdout = false;
    bool check_budget = false;
    stratum::bench::PerfRegressionThresholds perf_thresh{};
    bool frame_ratio_set = false;
    bool mem_ratio_set = false;

    for (int j = 2; j < argc; ++j) {
        if (std::string_view(argv[j]) == "--json") {
            if (j + 1 >= argc || argv[j + 1][0] == '\0' || argv[j + 1][0] == '-') {
                json_stdout = true;
            }
        }
    }
    if (json_stdout) {
        stratum::set_log_stderr_only(true);
    }

    auto emit_bench_error = [&](const std::string& msg, stratum::ErrorCode code, int rc) -> int {
        if (json_stdout) {
            stratum::scene::JsonValue err_j = stratum::scene::JsonValue::make_object();
            err_j.set("ok", false);
            err_j.set("passed", false);
            err_j.set("error_code", std::string(stratum::to_string(code)));
            err_j.set("error", msg);
            const std::string txt = stratum::scene::dump_json(err_j, 2) + "\n";
            std::fwrite(txt.data(), 1, txt.size(), stdout);
        }
        std::fprintf(stderr, "%s\n", msg.c_str());
        return rc;
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                (void)emit_bench_error(
                    "Missing value for " + std::string(flag),
                    stratum::ErrorCode::InvalidArgument, 2);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_bench_usage(stdout, argv0);
            return 0;
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.scene = v;
        } else if (arg == "--frames") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, cfg.frames) || cfg.frames == 0) {
                return emit_bench_error("Invalid --frames value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--warmup") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, cfg.warmup)) {
                return emit_bench_error("Invalid --warmup value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--width") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, cfg.width) || cfg.width == 0) {
                return emit_bench_error("Invalid --width value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--height") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, cfg.height) || cfg.height == 0) {
                return emit_bench_error("Invalid --height value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--gpu") {
            const char* v = need_val(arg);
            if (!v) return 2;
            auto sel = stratum::rhi::parse_vk_device_selection(v);
            if (!sel) {
                return emit_bench_error(
                    std::string("Invalid --gpu selector '") + v + "': " + sel.error().message,
                    stratum::ErrorCode::InvalidArgument, 2);
            }
            cfg.device_selection = std::move(*sel);
        } else if (arg == "--json") {
            if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                json_path = argv[++i];
            } else {
                json_stdout = true;
            }
        } else if (arg == "--write-report") {
            const char* v = need_val(arg);
            if (!v) return 2;
            write_report_path = v;
        } else if (arg == "--check-budget") {
            check_budget = true;
        } else if (arg == "--budget-dir") {
            const char* v = need_val(arg);
            if (!v) return 2;
            budget_dir = v;
            check_budget = true;
        } else if (arg == "--budget-file") {
            const char* v = need_val(arg);
            if (!v) return 2;
            budget_file = v;
            check_budget = true;
        } else if (arg == "--baseline") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (*v == '\0') {
                return emit_bench_error("--baseline requires a non-empty path", stratum::ErrorCode::InvalidArgument, 2);
            }
            baseline_path = v;
        } else if (arg == "--save-baseline") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (*v == '\0') {
                return emit_bench_error("--save-baseline requires a non-empty path", stratum::ErrorCode::InvalidArgument, 2);
            }
            save_baseline_path = v;
        } else if (arg == "--max-frame-ratio") {
            const char* v = need_val(arg);
            if (!v) return 2;
            double r = 0.0;
            if (!parse_f64(v, r) || r <= 0.0) {
                return emit_bench_error("Invalid --max-frame-ratio value", stratum::ErrorCode::InvalidArgument, 2);
            }
            perf_thresh.max_frame_ratio = r;
            frame_ratio_set = true;
        } else if (arg == "--max-mem-ratio") {
            const char* v = need_val(arg);
            if (!v) return 2;
            double r = 0.0;
            if (!parse_f64(v, r) || r <= 0.0) {
                return emit_bench_error("Invalid --max-mem-ratio value", stratum::ErrorCode::InvalidArgument, 2);
            }
            perf_thresh.max_mem_ratio = r;
            mem_ratio_set = true;
        } else if (arg == "--max-regression-pct") {
            const char* v = need_val(arg);
            if (!v) return 2;
            double pct = 0.0;
            if (!parse_f64(v, pct) || pct < 0.0) {
                return emit_bench_error("Invalid --max-regression-pct value", stratum::ErrorCode::InvalidArgument, 2);
            }
            const double ratio = 1.0 + pct / 100.0;
            if (!frame_ratio_set) perf_thresh.max_frame_ratio = ratio;
            if (!mem_ratio_set) perf_thresh.max_mem_ratio = ratio;
        } else {
            if (!json_stdout) {
                print_bench_usage(stderr, argv0);
            }
            return emit_bench_error(
                "Unknown option for bench: " + std::string(arg),
                stratum::ErrorCode::InvalidArgument, 2);
        }
    }

    if (!budget_file.empty() && !budget_dir.empty()) {
        return emit_bench_error(
            "Specify either --budget-file or --budget-dir, not both",
            stratum::ErrorCode::InvalidArgument, 2);
    }

    std::optional<stratum::core::PerfBudgetProfile> explicit_budget_profile;
    std::vector<stratum::core::PerfBudgetProfile> budget_profiles;
    if (check_budget) {
        if (!budget_file.empty()) {
            auto pres = stratum::core::load_perf_budget_profile(budget_file);
            if (!pres) {
                return emit_bench_error(
                    "Failed loading budget file '" + budget_file.string() + "': " + pres.error().message,
                    pres.error().code, 1);
            }
            explicit_budget_profile = std::move(*pres);
        } else {
            const std::filesystem::path resolved_dir =
                budget_dir.empty() ? stratum::core::resolve_default_budget_dir() : budget_dir;
            if (resolved_dir.empty()) {
                return emit_bench_error(
                    "Failed locating default hardware budget directory (pass --budget-dir or --budget-file)",
                    stratum::ErrorCode::NotFound, 1);
            }
            auto dres = stratum::core::load_perf_budget_profiles_dir(resolved_dir);
            if (!dres) {
                return emit_bench_error(
                    "Failed loading budget profiles from '" + resolved_dir.string() + "': " + dres.error().message,
                    dres.error().code, 1);
            }
            budget_profiles = std::move(*dres);
        }
    }

    auto res = stratum::bench::run_benchmarks(cfg);
    if (!res) {
        return emit_bench_error(
            "Benchmark failed: " + res.error().message,
            res.error().code, 1);
    }

    std::optional<stratum::core::PerfBudgetReport> budget_report;
    if (check_budget) {
        const auto hw = stratum::bench::make_bench_hardware_fingerprint(*res);
        const auto samples = stratum::bench::make_bench_budget_samples(*res);
        if (explicit_budget_profile.has_value()) {
            budget_report = stratum::core::evaluate_perf_budget(hw, *explicit_budget_profile, samples);
        } else {
            budget_report = stratum::core::evaluate_perf_budgets(hw, budget_profiles, samples);
        }
    }

    const stratum::core::PerfBudgetReport* budget_ptr = budget_report ? &(*budget_report) : nullptr;
    if (json_stdout) {
        const std::string json_str = stratum::bench::format_bench_json(*res, budget_ptr) + "\n";
        std::fwrite(json_str.data(), 1, json_str.size(), stdout);
    } else {
        const std::string summary = stratum::bench::format_bench_summary(*res);
        std::fwrite(summary.data(), 1, summary.size(), stdout);
        if (budget_report) {
            const std::string bsum = stratum::core::format_perf_budget_report_summary(*budget_report);
            std::fwrite(bsum.data(), 1, bsum.size(), stdout);
        }
    }

    if (!json_path.empty()) {
        if (json_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(json_path.parent_path(), ec);
            if (ec) {
                std::fprintf(stderr, "Failed to create directory for '%s': %s\n",
                             json_path.string().c_str(), ec.message().c_str());
                return 1;
            }
        }
        std::ofstream ofs(json_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            std::fprintf(stderr, "Failed to open JSON output path: %s\n",
                         json_path.string().c_str());
            return 1;
        }
        const std::string json_str = stratum::bench::format_bench_json(*res, budget_ptr);
        ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
        if (!ofs.good()) {
            std::fprintf(stderr, "Failed writing JSON output: %s\n",
                         json_path.string().c_str());
            return 1;
        }
        if (!json_stdout) {
            std::printf("Wrote JSON benchmark report to: %s\n", json_path.string().c_str());
        }
    }

    if (!write_report_path.empty()) {
        if (budget_report) {
            if (auto st = stratum::core::write_perf_budget_report_json(write_report_path, *budget_report); !st) {
                std::fprintf(stderr, "Failed writing budget report '%s': %s\n",
                             write_report_path.string().c_str(), st.error().message.c_str());
                return 1;
            }
        } else {
            if (write_report_path.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(write_report_path.parent_path(), ec);
            }
            std::ofstream ofs(write_report_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                std::fprintf(stderr, "Failed to open report output path: %s\n",
                             write_report_path.string().c_str());
                return 1;
            }
            const std::string json_str = stratum::bench::format_bench_json(*res, nullptr);
            ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
            if (!ofs.good()) {
                std::fprintf(stderr, "Failed writing report output: %s\n",
                             write_report_path.string().c_str());
                return 1;
            }
        }
        if (!json_stdout) {
            std::printf("Wrote report to: %s\n", write_report_path.string().c_str());
        }
    }

    if (!res->all_teardowns_clean) {
        std::fprintf(stderr, "Memory leak detected after benchmark teardown!\n");
        return 1;
    }

    if (budget_report && !budget_report->passed) {
        return 1;
    }

    if (!baseline_path.empty()) {
        auto base_res = stratum::bench::load_perf_baseline(baseline_path);
        if (!base_res) {
            std::fprintf(stderr, "Failed loading baseline '%s': %s\n",
                         baseline_path.string().c_str(), base_res.error().message.c_str());
            return 1;
        }
        const auto report = stratum::bench::evaluate_perf_regression(*res, *base_res, perf_thresh);
        if (!json_stdout || !report.passed || !report.scenes_without_baseline.empty()) {
            const std::string rep_str = stratum::bench::format_perf_regression_report(report);
            std::fwrite(rep_str.data(), 1, rep_str.size(), json_stdout ? stderr : stdout);
        }
        if (!report.passed) {
            return 1;
        }
    }

    // Saved last: a run that failed a check must not become the baseline, and with the same path for both options
    // the comparison has to read the old file first.
    if (!save_baseline_path.empty()) {
        if (auto st = stratum::bench::save_perf_baseline(save_baseline_path, *res); !st) {
            std::fprintf(stderr, "Failed saving baseline '%s': %s\n",
                         save_baseline_path.string().c_str(), st.error().message.c_str());
            return 1;
        }
        if (!json_stdout) {
            std::printf("Saved performance baseline to: %s\n", save_baseline_path.string().c_str());
        }
    }

    return 0;
}
#else
int cmd_editor(int /*argc*/, char** /*argv*/, const std::vector<std::filesystem::path>& /*global_plugins*/) {
    std::fprintf(stderr, "Stratum Editor is unavailable in STRATUM_NO_VULKAN / CPU-only builds.\n");
    return 1;
}

int cmd_bench(int /*argc*/, char** /*argv*/) {
    std::fprintf(stderr, "Stratum GPU Benchmark suite is unavailable in STRATUM_NO_VULKAN / CPU-only builds.\n");
    return 1;
}
#endif

void print_mcp_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s mcp [options]\n"
        "  --project <dir>         Project root directory\n"
        "  --scene <path>          Initial .stscene file to load into the session\n"
        "  --allow-missing-scene   Allow opening an initially nonexistent --scene path (enforces MustBeAbsent on first save)\n"
        "  --headless              Run in headless mode (default true)\n"
        "  --plugin <path>         Load a Stratum plugin shared library (repeatable)\n"
        "  -h, --help              Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_tool_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s tool <tool_name> [options]\n"
        "  --args <json>           JSON arguments object for the tool\n"
        "  --args-file <path>      File containing JSON arguments object\n"
        "  --project <dir>         Project root directory\n"
        "  --scene <path>          Initial .stscene file to load into the session\n"
        "  --allow-missing-scene   Allow opening an initially nonexistent --scene path (enforces MustBeAbsent on first save)\n"
        "  --list                  List all available structured tools\n"
        "  --plugin <path>         Load a Stratum plugin shared library (repeatable)\n"
        "  -h, --help              Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

int cmd_mcp(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    stratum::mcp::AuthoringSessionConfig cfg{};
    cfg.headless = true;
    std::vector<std::filesystem::path> plugin_paths = global_plugins;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_mcp_usage(stdout, argv0);
            return 0;
        } else if (arg == "--project") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.project_dir = v;
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.scene_path = v;
        } else if (arg == "--allow-missing-scene") {
            cfg.allow_missing_scene = true;
        } else if (arg == "--headless") {
            cfg.headless = true;
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            plugin_paths.emplace_back(v);
        } else {
            std::fprintf(stderr, "Unknown option for mcp: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_mcp_usage(stderr, argv0);
            return 2;
        }
    }

    // Redirect ALL engine logs strictly to stderr & ensure binary stdio for exact Content-Length framing!
    stratum::core::os_set_stdio_binary();
    stratum::set_log_stderr_only(true);

    int rc = 0;
    {
        stratum::plugin::PluginManager pm;
        for (const std::filesystem::path& pp : plugin_paths) {
            if (auto pres = pm.load_plugin(pp); !pres) {
                std::fprintf(stderr, "Failed loading plugin '%s': %s\n",
                             pp.string().c_str(), pres.error().message.c_str());
                pm.unload_all();
                return 1;
            }
        }

        stratum::mcp::AuthoringSession session;
        session.set_plugin_manager(&pm);
#if !defined(STRATUM_NO_VULKAN)
        session.set_gpu_backend(stratum::mcp::create_vulkan_mcp_backend());
#endif
        if (auto st = session.init(cfg); !st) {
            std::fprintf(stderr, "MCP session init failed: %s\n", st.error().message.c_str());
            pm.unload_all();
            return 1;
        }

        stratum::mcp::McpServer server(session);
        rc = server.serve(std::cin, std::cout);
        session.set_plugin_manager(nullptr);
        session.shutdown();
        pm.unload_all();
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after MCP server teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(live_bytes));
        return 1;
    }
    return rc;
}

int cmd_tool(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    stratum::mcp::AuthoringSessionConfig cfg{};
    cfg.headless = true;
    std::string tool_name;
    std::string args_json_str;
    std::filesystem::path args_file;
    bool list_only = false;
    std::vector<std::filesystem::path> plugin_paths = global_plugins;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_tool_usage(stdout, argv0);
            return 0;
        } else if (arg == "--list") {
            list_only = true;
        } else if (arg == "--args") {
            const char* v = need_val(arg);
            if (!v) return 2;
            args_json_str = v;
        } else if (arg == "--args-file") {
            const char* v = need_val(arg);
            if (!v) return 2;
            args_file = v;
        } else if (arg == "--project") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.project_dir = v;
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.scene_path = v;
        } else if (arg == "--allow-missing-scene") {
            cfg.allow_missing_scene = true;
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            plugin_paths.emplace_back(v);
        } else if (!arg.empty() && arg.front() == '-') {
            std::fprintf(stderr, "Unknown option for tool: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_tool_usage(stderr, argv0);
            return 2;
        } else if (tool_name.empty()) {
            tool_name = std::string(arg);
        } else {
            std::fprintf(stderr, "Unexpected positional argument: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    stratum::set_log_stderr_only(true);

    if (list_only) {
        stratum::plugin::PluginManager pm;
        for (const std::filesystem::path& pp : plugin_paths) {
            if (auto pres = pm.load_plugin(pp); !pres) {
                std::fprintf(stderr, "Failed loading plugin '%s': %s\n",
                             pp.string().c_str(), pres.error().message.c_str());
                pm.unload_all();
                return 1;
            }
        }
        stratum::mcp::AuthoringSession session;
        session.set_plugin_manager(&pm);
        stratum::scene::JsonValue arr = stratum::scene::JsonValue::make_array();
        for (const auto& def : session.all_tool_definitions()) {
            stratum::scene::JsonValue o = stratum::scene::JsonValue::make_object();
            o.set("name", def.name);
            o.set("description", def.description);
            arr.push_back(std::move(o));
        }
        session.set_plugin_manager(nullptr);
        pm.unload_all();
        const std::string out = stratum::scene::dump_json(arr, 2);
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fputc('\n', stdout);
        return 0;
    }

    if (tool_name.empty()) {
        std::fprintf(stderr, "tool requires <tool_name> or --list\n");
        print_tool_usage(stderr, argv0);
        return 2;
    }

    if (!args_file.empty()) {
        std::ifstream ifs(args_file, std::ios::binary);
        if (!ifs.is_open()) {
            std::fprintf(stderr, "Failed to open --args-file: %s\n", args_file.string().c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        args_json_str = ss.str();
    }

    stratum::scene::JsonValue args_val = stratum::scene::JsonValue::make_object();
    if (!args_json_str.empty()) {
        auto parsed = stratum::scene::parse_json(args_json_str);
        if (!parsed || !parsed->is_object()) {
            std::fprintf(stderr, "Invalid JSON object in --args\n");
            return 2;
        }
        args_val = std::move(*parsed);
    }

    int exit_code = 0;
    {
        stratum::plugin::PluginManager pm;
        for (const std::filesystem::path& pp : plugin_paths) {
            if (auto pres = pm.load_plugin(pp); !pres) {
                std::fprintf(stderr, "Failed loading plugin '%s': %s\n",
                             pp.string().c_str(), pres.error().message.c_str());
                pm.unload_all();
                return 1;
            }
        }

        stratum::mcp::AuthoringSession session;
        session.set_plugin_manager(&pm);
#if !defined(STRATUM_NO_VULKAN)
        session.set_gpu_backend(stratum::mcp::create_vulkan_mcp_backend());
#endif
        if (auto st = session.init(cfg); !st) {
            std::fprintf(stderr, "Session init failed: %s\n", st.error().message.c_str());
            pm.unload_all();
            return 1;
        }
        auto res = session.call_tool(tool_name, args_val);
        if (!res) {
            std::fprintf(stderr, "Tool '%s' failed: %s\n", tool_name.c_str(), res.error().message.c_str());
            exit_code = 1;
        } else {
            const std::string out = stratum::scene::dump_json(*res, 2);
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fputc('\n', stdout);
            if (res->is_object()) {
                if (const auto* ok_val = res->find("ok"); ok_val && ok_val->is_bool() && !ok_val->bool_val) {
                    exit_code = 1;
                }
            }
        }
        session.set_plugin_manager(nullptr);
        session.shutdown();
        pm.unload_all();
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after tool execution: %llu bytes live\n",
                     static_cast<unsigned long long>(live_bytes));
        return 1;
    }
    return exit_code;
}

struct CliImpairmentArgs {
    stratum::network::NetworkImpairmentPreset preset = stratum::network::NetworkImpairmentPreset::None;
    bool preset_set = false;
    bool has_latency = false;
    double latency_ms = 0.0;
    bool has_jitter = false;
    double jitter_ms = 0.0;
    bool has_burst_loss = false;
    double burst_loss = 0.0;
    bool has_reorder = false;
    double reorder_rate = 0.0;
    bool has_dup = false;
    double dup_rate = 0.0;
    bool has_bw = false;
    double bw_kbps = 0.0;
    bool has_mtu = false;
    uint32_t mtu_bytes = 0u;
    bool has_blackout = false;
    double blackout_ms = 0.0;
    bool has_seed = false;
    uint64_t seed = 0x517cc1b727220a95ULL;

    [[nodiscard]] bool any_override() const noexcept {
        return preset_set || has_latency || has_jitter || has_burst_loss ||
               has_reorder || has_dup || has_bw || has_mtu || has_blackout;
    }

    [[nodiscard]] stratum::network::NetworkImpairmentProfile build_profile(
        stratum::network::NetworkImpairmentPreset default_preset) const noexcept {
        const auto p = preset_set ? preset : default_preset;
        auto prof = stratum::network::make_impairment_profile(p, has_seed ? seed : 0x517cc1b727220a95ULL);
        if (has_latency) prof.base_latency_ms = latency_ms;
        if (has_jitter) prof.jitter_ms = jitter_ms;
        if (has_burst_loss) prof.set_burst_loss(burst_loss);
        if (has_reorder) {
            prof.reorder_rate = reorder_rate;
            if (prof.reorder_delay_ms <= 0.0 && reorder_rate > 0.0) {
                prof.reorder_delay_ms = 35.0;
            }
        }
        if (has_dup) prof.duplicate_rate = dup_rate;
        if (has_bw) prof.bandwidth_kbps = bw_kbps;
        if (has_mtu) prof.mtu_bytes = static_cast<size_t>(mtu_bytes);
        if (has_blackout) {
            if (blackout_ms > 0.0) {
                if (prof.blackout_start_sec < 0.0) prof.blackout_start_sec = 0.6;
                prof.blackout_duration_sec = blackout_ms * 0.001;
            } else {
                prof.blackout_start_sec = -1.0;
                prof.blackout_duration_sec = 0.0;
            }
        }
        return prof;
    }
};

// Returns 1 if consumed, 0 if unrecognized, -1 on validation error
int try_parse_impairment_arg(std::string_view arg,
                             int& i,
                             int argc,
                             char** argv,
                             CliImpairmentArgs& out,
                             std::string* err_out = nullptr) {
    auto report_err = [&](const std::string& msg) -> int {
        if (err_out != nullptr) {
            *err_out = msg;
        } else {
            std::fprintf(stderr, "%s\n", msg.c_str());
        }
        return -1;
    };
    auto need_val = [&](std::string_view flag) -> const char* {
        if (i + 1 >= argc) {
            (void)report_err("Missing value for " + std::string(flag));
            return nullptr;
        }
        return argv[++i];
    };

    if (arg == "--net-profile" || arg == "--profile") {
        const char* v = need_val(arg);
        if (!v || !stratum::network::parse_impairment_preset(v, out.preset)) {
            return report_err("Invalid " + std::string(arg) +
                              " value (expected clean|none|lan|wifi|mobile|mobile_4g|hostile|blackout|blackout_3s)");
        }
        out.preset_set = true;
        return 1;
    }
    if (arg == "--latency-ms") {
        const char* v = need_val(arg);
        if (!v || !parse_f64(v, out.latency_ms) || out.latency_ms < 0.0 || out.latency_ms > 5000.0) {
            return report_err("Invalid --latency-ms value (expected 0..5000)");
        }
        out.has_latency = true;
        return 1;
    }
    if (arg == "--jitter-ms") {
        const char* v = need_val(arg);
        if (!v || !parse_f64(v, out.jitter_ms) || out.jitter_ms < 0.0 || out.jitter_ms > 2000.0) {
            return report_err("Invalid --jitter-ms value (expected 0..2000)");
        }
        out.has_jitter = true;
        return 1;
    }
    if (arg == "--burst-loss") {
        const char* v = need_val(arg);
        if (!v || !parse_f64(v, out.burst_loss) || out.burst_loss < 0.0 || out.burst_loss > 0.5) {
            return report_err("Invalid --burst-loss value (expected 0..0.5)");
        }
        out.has_burst_loss = true;
        return 1;
    }
    if (arg == "--reorder-rate") {
        const char* v = need_val(arg);
        if (!v || !parse_f64(v, out.reorder_rate) || out.reorder_rate < 0.0 || out.reorder_rate > 0.5) {
            return report_err("Invalid --reorder-rate value (expected 0..0.5)");
        }
        out.has_reorder = true;
        return 1;
    }
    if (arg == "--dup-rate") {
        const char* v = need_val(arg);
        if (!v || !parse_f64(v, out.dup_rate) || out.dup_rate < 0.0 || out.dup_rate > 0.5) {
            return report_err("Invalid --dup-rate value (expected 0..0.5)");
        }
        out.has_dup = true;
        return 1;
    }
    if (arg == "--bw-kbps") {
        const char* v = need_val(arg);
        if (!v || !parse_f64(v, out.bw_kbps) || out.bw_kbps < 0.0 || out.bw_kbps > 1000000.0) {
            return report_err("Invalid --bw-kbps value");
        }
        out.has_bw = true;
        return 1;
    }
    if (arg == "--mtu") {
        const char* v = need_val(arg);
        if (!v || !parse_u32(v, out.mtu_bytes) || out.mtu_bytes > 65535u) {
            return report_err("Invalid --mtu value");
        }
        out.has_mtu = true;
        return 1;
    }
    if (arg == "--blackout-ms") {
        const char* v = need_val(arg);
        if (!v || !parse_f64(v, out.blackout_ms) || out.blackout_ms < 0.0 || out.blackout_ms > 30000.0) {
            return report_err("Invalid --blackout-ms value (expected 0..30000)");
        }
        out.has_blackout = true;
        return 1;
    }
    if (arg == "--seed") {
        const char* v = need_val(arg);
        if (!v || !parse_u64(v, out.seed)) {
            return report_err("Invalid --seed value");
        }
        out.has_seed = true;
        return 1;
    }
    return 0;
}

stratum::scene::JsonValue impairment_telemetry_to_json(const stratum::network::ImpairmentTelemetry& t) {
    stratum::scene::JsonValue j = stratum::scene::JsonValue::make_object();
    j.set("packets_sent", stratum::scene::JsonValue(t.packets_sent));
    j.set("packets_delivered", stratum::scene::JsonValue(t.packets_delivered));
    j.set("packets_received", stratum::scene::JsonValue(t.packets_received));
    j.set("dropped_loss", stratum::scene::JsonValue(t.dropped_loss));
    j.set("dropped_blackout", stratum::scene::JsonValue(t.dropped_blackout));
    j.set("dropped_mtu", stratum::scene::JsonValue(t.dropped_mtu));
    j.set("dropped_bw", stratum::scene::JsonValue(t.dropped_bw));
    j.set("duplicated", stratum::scene::JsonValue(t.duplicated));
    j.set("reordered", stratum::scene::JsonValue(t.reordered));
    j.set("min_added_delay_ms", stratum::scene::JsonValue(t.min_added_delay_ms));
    j.set("avg_added_delay_ms", stratum::scene::JsonValue(t.avg_added_delay_ms));
    j.set("max_added_delay_ms", stratum::scene::JsonValue(t.max_added_delay_ms));
    j.set("p95_added_delay_ms", stratum::scene::JsonValue(t.p95_added_delay_ms));
    return j;
}

int cmd_server(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");

    stratum::network::DedicatedServerConfig cfg{};
    cfg.port = 0u;
    cfg.use_udp = false;
    cfg.shard_count = 2u;
    cfg.max_clients = 256u;
    cfg.tick_rate_hz = 20.0f;
    cfg.client_budget_kbps = 64.0;
    cfg.loopback_bot_count = 0u;
    cfg.worker_threads = 2u;

    uint32_t ticks = 60u;
    bool port_specified = false;
    bool udp_forced = false;
    bool emit_json = false;
    std::filesystem::path scene_path;
    CliImpairmentArgs imp_args{};

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_server_usage(stdout, argv0);
            return 0;
        } else if (arg == "--udp") {
            udp_forced = true;
        } else if (arg == "--json") {
            emit_json = true;
        } else if (arg == "--port") {
            const char* v = need_val(arg);
            uint32_t p = 0;
            if (!v || !parse_u32(v, p) || p > 65535u) {
                std::fprintf(stderr, "Invalid --port value\n");
                return 2;
            }
            cfg.port = static_cast<uint16_t>(p);
            port_specified = true;
        } else if (arg == "--shards") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.shard_count) || cfg.shard_count == 0u || cfg.shard_count > 64u) {
                std::fprintf(stderr, "Invalid --shards value (expected 1..64)\n");
                return 2;
            }
        } else if (arg == "--max-clients") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.max_clients) || cfg.max_clients == 0u || cfg.max_clients > 4096u) {
                std::fprintf(stderr, "Invalid --max-clients value (expected 1..4096)\n");
                return 2;
            }
        } else if (arg == "--tick-rate") {
            const char* v = need_val(arg);
            double hz = 0.0;
            if (!v || !parse_f64(v, hz) || hz < 1.0 || hz > 240.0) {
                std::fprintf(stderr, "Invalid --tick-rate value (expected 1..240)\n");
                return 2;
            }
            cfg.tick_rate_hz = static_cast<float>(hz);
        } else if (arg == "--ticks") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, ticks)) {
                std::fprintf(stderr, "Invalid --ticks value\n");
                return 2;
            }
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            scene_path = v;
        } else if (arg == "--loopback-bots") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.loopback_bot_count) || cfg.loopback_bot_count > 1024u) {
                std::fprintf(stderr, "Invalid --loopback-bots value\n");
                return 2;
            }
        } else if (arg == "--budget-kbps") {
            const char* v = need_val(arg);
            double kbps = 0.0;
            if (!v || !parse_f64(v, kbps) || kbps < 4.0 || kbps > 100000.0) {
                std::fprintf(stderr, "Invalid --budget-kbps value\n");
                return 2;
            }
            cfg.client_budget_kbps = kbps;
        } else if (arg == "--packet-loss") {
            const char* v = need_val(arg);
            double loss = 0.0;
            if (!v || !parse_f64(v, loss) || loss < 0.0 || loss > 0.5) {
                std::fprintf(stderr, "Invalid --packet-loss value (expected 0..0.5)\n");
                return 2;
            }
            cfg.loopback_config.drop_rate = static_cast<float>(loss);
        } else {
            const int rc_imp = try_parse_impairment_arg(arg, i, argc, argv, imp_args);
            if (rc_imp < 0) return 2;
            if (rc_imp == 0) {
                std::fprintf(stderr, "Unknown option for server: %.*s\n",
                             static_cast<int>(arg.size()), arg.data());
                print_server_usage(stderr, argv0);
                return 2;
            }
        }
    }

    if (imp_args.any_override()) {
        cfg.impairment_profile = imp_args.build_profile(stratum::network::NetworkImpairmentPreset::None);
        if (cfg.impairment_profile.blackout_duration_sec > 0.0) {
            cfg.heartbeat_timeout_sec = std::max(cfg.heartbeat_timeout_sec,
                                                 cfg.impairment_profile.blackout_duration_sec + 2.0);
        }
    }

    if (udp_forced || (cfg.loopback_bot_count == 0u && (port_specified || !udp_forced))) {
        cfg.use_udp = (cfg.loopback_bot_count == 0u) || udp_forced;
    }

    stratum::network::DedicatedServerStats stats{};
    stratum::network::ImpairmentTelemetry imp_telem{};
    uint32_t scene_entities_loaded = 0u;
    {
        stratum::network::DedicatedServer srv;
        if (auto st = srv.init(cfg); !st) {
            std::fprintf(stderr, "DedicatedServer init failed: %s\n", st.error().message.c_str());
            return 1;
        }

        if (!scene_path.empty()) {
            auto sdoc = stratum::scene::load_stscene(scene_path);
            if (!sdoc) {
                std::fprintf(stderr, "Failed to load scene '%s': %s\n",
                             scene_path.string().c_str(), sdoc.error().message.c_str());
                srv.shutdown();
                return 1;
            }
            for (const auto& ent : sdoc->entities) {
                if (srv.spawn_world_entity(0u, ent.pos, stratum::Float3{0.0f, 0.0f, 0.0f}, 0.75f, 0u).has_value()) {
                    ++scene_entities_loaded;
                }
            }
        }

        srv.run_ticks(ticks);
        stats = srv.stats();
        imp_telem = srv.impairment_telemetry();
        srv.shutdown();
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();

    if (emit_json) {
        stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
        root.set("status", stratum::scene::JsonValue(live_bytes == 0ULL ? "ok" : "leak"));
        root.set("transport", stratum::scene::JsonValue(cfg.use_udp ? "udp" : "loopback"));
        root.set("net_profile", stratum::scene::JsonValue(std::string(stratum::network::to_string(imp_args.preset))));
        root.set("bound_port", stratum::scene::JsonValue(static_cast<uint32_t>(stats.bound_port)));
        root.set("shards", stratum::scene::JsonValue(stats.shard_count));
        root.set("max_clients", stratum::scene::JsonValue(cfg.max_clients));
        root.set("active_clients", stratum::scene::JsonValue(stats.active_clients));
        root.set("peak_clients", stratum::scene::JsonValue(stats.peak_clients));
        root.set("ticks", stratum::scene::JsonValue(stats.ticks_executed));
        root.set("tick_rate_hz", stratum::scene::JsonValue(static_cast<double>(cfg.tick_rate_hz)));
        root.set("elapsed_sim_sec", stratum::scene::JsonValue(stats.elapsed_sim_sec));
        root.set("replicated_entities", stratum::scene::JsonValue(stats.replicated_entities));
        root.set("ghost_entities", stratum::scene::JsonValue(stats.ghost_entities));
        root.set("scene_entities_loaded", stratum::scene::JsonValue(scene_entities_loaded));
        root.set("packets_sent", stratum::scene::JsonValue(stats.packets_sent));
        root.set("packets_received", stratum::scene::JsonValue(stats.packets_received));
        root.set("bytes_sent", stratum::scene::JsonValue(stats.bytes_sent));
        root.set("bytes_received", stratum::scene::JsonValue(stats.bytes_received));
        root.set("handoffs_started", stratum::scene::JsonValue(stats.handoffs_started));
        root.set("handoffs_completed", stratum::scene::JsonValue(stats.handoffs_completed));
        root.set("client_redirects", stratum::scene::JsonValue(stats.client_redirects_sent));
        root.set("heartbeats_received", stratum::scene::JsonValue(stats.heartbeats_received));
        root.set("heartbeat_evictions", stratum::scene::JsonValue(stats.heartbeat_evictions));
        root.set("reconnect_resyncs", stratum::scene::JsonValue(stats.reconnect_resyncs));
        root.set("orphaned_entities_reclaimed", stratum::scene::JsonValue(stats.orphaned_entities_reclaimed));
        root.set("stale_inputs_dropped", stratum::scene::JsonValue(stats.stale_inputs_dropped));
        root.set("tokens_accepted", stratum::scene::JsonValue(stats.tokens_accepted));
        root.set("tokens_rejected", stratum::scene::JsonValue(stats.tokens_rejected));
        root.set("lag_comp_queries", stratum::scene::JsonValue(stats.lag_comp_queries));
        root.set("lag_comp_hits", stratum::scene::JsonValue(stats.lag_comp_hits));
        root.set("near_updates", stratum::scene::JsonValue(stats.near_updates));
        root.set("mid_updates", stratum::scene::JsonValue(stats.mid_updates));
        root.set("far_updates", stratum::scene::JsonValue(stats.far_updates));
        root.set("snapshot_acks", stratum::scene::JsonValue(stats.snapshot_acks_received));
        root.set("snapshot_losses", stratum::scene::JsonValue(stats.snapshot_losses_detected));
        root.set("avg_congestion_scale", stratum::scene::JsonValue(stats.avg_congestion_scale));
        root.set("avg_srtt_ms", stratum::scene::JsonValue(stats.avg_srtt_ms));
        root.set("avg_client_kbps", stratum::scene::JsonValue(stats.avg_client_kbps));
        root.set("peak_client_kbps", stratum::scene::JsonValue(stats.peak_client_kbps));
        root.set("budget_kbps_cap", stratum::scene::JsonValue(stats.budget_kbps_cap));
        root.set("budget_compliant", stratum::scene::JsonValue(stats.budget_compliant));
        root.set("impairment_telemetry", impairment_telemetry_to_json(imp_telem));
        root.set("live_bytes", stratum::scene::JsonValue(live_bytes));

        const std::string out = stratum::scene::dump_json(root, 2);
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fputc('\n', stdout);
    } else {
        std::printf(
            "StratumServer | transport=%s | profile=%.*s | port=%u | shards=%u | clients=%u/%u | entities=%u | "
            "ticks=%u | handoffs=%llu | redirects=%llu | lag_hits=%llu/%llu | "
            "loss=%llu | reorder=%llu | dup=%llu | bw=%.2f/%.2f<=%.2fkbps | compliant=%s | live_bytes=%llu\n",
            cfg.use_udp ? "udp" : "loopback",
            static_cast<int>(stratum::network::to_string(imp_args.preset).size()),
            stratum::network::to_string(imp_args.preset).data(),
            static_cast<unsigned>(stats.bound_port),
            stats.shard_count,
            stats.active_clients,
            stats.peak_clients,
            stats.replicated_entities,
            stats.ticks_executed,
            static_cast<unsigned long long>(stats.handoffs_completed),
            static_cast<unsigned long long>(stats.client_redirects_sent),
            static_cast<unsigned long long>(stats.lag_comp_hits),
            static_cast<unsigned long long>(stats.lag_comp_queries),
            static_cast<unsigned long long>(imp_telem.dropped_loss),
            static_cast<unsigned long long>(imp_telem.reordered),
            static_cast<unsigned long long>(imp_telem.duplicated),
            stats.avg_client_kbps,
            stats.peak_client_kbps,
            stats.budget_kbps_cap,
            stats.budget_compliant ? "true" : "false",
            static_cast<unsigned long long>(live_bytes));
    }

    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after server shutdown: %llu bytes live\n",
                     static_cast<unsigned long long>(live_bytes));
        return 1;
    }
    return 0;
}

int cmd_net_test(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    bool emit_json = false;
    for (int j = 2; j < argc; ++j) {
        if (std::string_view(argv[j]) == "--json") {
            emit_json = true;
            break;
        }
    }
    if (emit_json) {
        stratum::set_log_stderr_only(true);
    }

    auto fail_net_test = [&](int rc, const std::string& msg) -> int {
        if (emit_json) {
            stratum::scene::JsonValue err = stratum::scene::JsonValue::make_object();
            err.set("status", stratum::scene::JsonValue("error"));
            err.set("passed", stratum::scene::JsonValue(false));
            err.set("error", stratum::scene::JsonValue(msg));
            err.set("live_bytes", stratum::scene::JsonValue(stratum::MemoryTracker::total_live_bytes()));
            const std::string out = stratum::scene::dump_json(err, 2);
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::fprintf(stderr, "%s\n", msg.c_str());
        }
        return rc;
    };

    CliImpairmentArgs imp_args{};
    bool scale_load = false;
    bool clients_specified = false;
    uint32_t client_count = 3u;
    uint32_t entity_count = 200u;
    uint32_t scale_ticks = 180u;
    bool churn_specified = false;
    bool enable_churn = false;
    bool use_udp_scale = false;
    double max_tick_p99_ms = 25.0;
    double max_bw_kbps = 64.0;
    uint32_t duration_ms = 0u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view /*flag*/) -> const char* {
            if (i + 1 >= argc) {
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_net_test_usage(stdout, argv0);
            return 0;
        } else if (arg == "--json") {
            emit_json = true;
        } else if (arg == "--scale-load") {
            scale_load = true;
        } else if (arg == "--churn") {
            scale_load = true;
            churn_specified = true;
            enable_churn = true;
        } else if (arg == "--no-churn") {
            scale_load = true;
            churn_specified = true;
            enable_churn = false;
        } else if (arg == "--udp") {
            scale_load = true;
            use_udp_scale = true;
        } else if (arg == "--loopback") {
            scale_load = true;
            use_udp_scale = false;
        } else if (arg == "--clients") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, client_count) || client_count == 0u || client_count > 256u) {
                return fail_net_test(2, "Invalid --clients value (expected 1..256)");
            }
            clients_specified = true;
            if (client_count > 16u) {
                scale_load = true;
            }
        } else if (arg == "--entities") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, entity_count) || entity_count > 4096u) {
                return fail_net_test(2, "Invalid --entities value (expected 0..4096)");
            }
            scale_load = true;
        } else if (arg == "--ticks") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, scale_ticks) || scale_ticks < 20u || scale_ticks > 5000u) {
                return fail_net_test(2, "Invalid --ticks value (expected 20..5000)");
            }
            scale_load = true;
        } else if (arg == "--max-tick-p99-ms") {
            const char* v = need_val(arg);
            if (!v || !parse_f64(v, max_tick_p99_ms) || !std::isfinite(max_tick_p99_ms) || max_tick_p99_ms <= 0.0) {
                return fail_net_test(2, "Invalid --max-tick-p99-ms value (expected finite value > 0)");
            }
            scale_load = true;
        } else if (arg == "--max-bw-kbps") {
            const char* v = need_val(arg);
            if (!v || !parse_f64(v, max_bw_kbps) || !std::isfinite(max_bw_kbps) ||
                max_bw_kbps < 4.0 || max_bw_kbps > 100000.0) {
                return fail_net_test(2, "Invalid --max-bw-kbps value (expected 4..100000)");
            }
            scale_load = true;
        } else if (arg == "--duration-ms") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, duration_ms) || duration_ms < 200u || duration_ms > 60000u) {
                return fail_net_test(2, "Invalid --duration-ms value (expected 200..60000)");
            }
        } else {
            std::string imp_err;
            const int rc_imp = try_parse_impairment_arg(arg, i, argc, argv, imp_args, &imp_err);
            if (rc_imp < 0) {
                return fail_net_test(2, imp_err);
            }
            if (rc_imp == 0) {
                if (!emit_json) {
                    print_net_test_usage(stderr, argv0);
                }
                return fail_net_test(2, "Unknown option for net-test: " + std::string(arg));
            }
        }
    }

    const auto active_preset = imp_args.preset_set
                                   ? imp_args.preset
                                   : stratum::network::NetworkImpairmentPreset::Hostile;

    if (scale_load) {
        stratum::network::NetScaleLoadConfig lcfg{};
        lcfg.client_count = clients_specified ? client_count : 64u;
        lcfg.extra_world_entities = entity_count;
        lcfg.ticks = scale_ticks;
        lcfg.use_udp = use_udp_scale;
        lcfg.enable_churn = churn_specified ? enable_churn : true;
        lcfg.profile = active_preset;
        lcfg.max_tick_p99_ms = max_tick_p99_ms;
        lcfg.max_bw_kbps = max_bw_kbps;
        if (imp_args.has_seed) {
            lcfg.seed = imp_args.seed;
        }
        if (imp_args.has_latency || imp_args.has_jitter || imp_args.has_burst_loss ||
            imp_args.has_reorder || imp_args.has_dup || imp_args.has_bw ||
            imp_args.has_mtu || imp_args.has_blackout || imp_args.has_seed) {
            lcfg.has_custom_impairment = true;
            lcfg.custom_impairment = imp_args.build_profile(active_preset);
        }

        auto res = stratum::network::run_net_scale_load(lcfg);
        if (!res.has_value()) {
            return fail_net_test(1, "net-test scale-load failed: " + res.error().message);
        }
        const stratum::network::NetScaleLoadReport& rep = *res;
        if (emit_json) {
            const std::string out = stratum::network::net_scale_load_report_to_json(rep, 2);
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::printf(
                "StratumNetScaleLoad | status=%s | outcome=%s | transport=%s | profile=%s | peak_clients=%u/%u | "
                "connects=%llu | disconnects=%llu | reconnects=%llu | tick_p50=%.3fms | tick_p95=%.3fms | tick_p99=%.3fms | "
                "tick_max=%.3fms@%u | over_budget=%u/%u | aoi_cull=%.1f%% | delta_comp=%.1f%% | tx_avg=%.1fkbps | tx_peak=%.1fkbps | throttled=%llu | "
                "lag_ok=%llu | lag_rej=%llu | resyncs=%llu | blackout_rec=%llu | ghosts=%u | leaks=%u | live_bytes=%llu\n",
                rep.passed ? "ok" : "fail",
                std::string(stratum::network::to_string(rep.outcome)).c_str(),
                rep.transport.c_str(),
                rep.profile.c_str(),
                rep.peak_clients,
                rep.configured_clients,
                static_cast<unsigned long long>(rep.total_connects),
                static_cast<unsigned long long>(rep.total_disconnects),
                static_cast<unsigned long long>(rep.total_reconnects),
                rep.server_tick_p50_ms,
                rep.server_tick_p95_ms,
                rep.server_tick_p99_ms,
                rep.server_tick_max_ms,
                rep.slowest_tick,
                rep.ticks_over_budget,
                rep.ticks_executed,
                rep.aoi_cull_ratio * 100.0,
                rep.delta_compression_ratio * 100.0,
                rep.avg_client_tx_kbps,
                rep.peak_client_tx_kbps,
                static_cast<unsigned long long>(rep.bw_throttled_packets),
                static_cast<unsigned long long>(rep.lag_comp_hits_verified),
                static_cast<unsigned long long>(rep.lag_comp_hits_rejected),
                static_cast<unsigned long long>(rep.baseline_resyncs),
                static_cast<unsigned long long>(rep.blackout_recoveries),
                rep.ghost_entities_remaining,
                rep.leaked_client_slots,
                static_cast<unsigned long long>(rep.live_bytes));
            if (!rep.passed && !rep.failure_reason.empty()) {
                std::fprintf(stderr, "Failure reason: %s\n", rep.failure_reason.c_str());
            }
        }
        return rep.passed ? 0 : 1;
    }

    const auto prof = imp_args.build_profile(active_preset);
    if (duration_ms == 0u) {
        duration_ms = (prof.blackout_duration_sec > 0.0)
                          ? static_cast<uint32_t>((prof.blackout_start_sec + prof.blackout_duration_sec + 1.5) * 1000.0)
                          : 1800u;
    }

    stratum::network::DedicatedServerStats srv_stats{};
    stratum::network::ImpairmentTelemetry total_telem{};
    uint32_t connected_clients = 0u;
    uint64_t total_snapshots_rx = 0ULL;
    uint64_t total_backward_snaps = 0ULL;
    uint64_t lag_comp_hits = 0ULL;
    uint64_t lag_comp_queries = 0ULL;
    uint32_t remaining_entities = 0u;
    size_t remaining_phys_bodies = 0u;
    size_t remaining_lag_tracks = 0u;
    bool passed = false;

    {
        stratum::network::DedicatedServerConfig scfg{};
        scfg.use_udp = true;
        scfg.port = 0u;
        scfg.shard_count = 2u;
        scfg.max_clients = std::max(16u, client_count + 4u);
        scfg.tick_rate_hz = 20.0f;
        scfg.client_budget_kbps = 96.0;
        scfg.heartbeat_timeout_sec = std::max(4.0, prof.blackout_duration_sec + 2.0);
        scfg.reconnect_grace_sec = 0.5;
        scfg.worker_threads = 2u;
        scfg.require_match_token = true;
        scfg.token_secret = "stratum-net-test-secret";
        scfg.impairment_profile = prof;

        stratum::network::DedicatedServer srv;
        if (auto st = srv.init(scfg); !st) {
            std::fprintf(stderr, "net-test server init failed: %s\n", st.error().message.c_str());
            return 1;
        }

        uint32_t target_net_id = 0u;
        if (auto r = srv.spawn_world_entity(8801u, stratum::Float3{8.0f, 1.0f, 0.0f},
                                            stratum::Float3{6.0f, 0.0f, 0.0f}, 1.0f, 0u)) {
            target_net_id = *r;
        }

        struct LiveUdpClient {
            std::unique_ptr<stratum::network::ImpairedTransport> transport;
            stratum::network::DedicatedServerClient client;
            stratum::network::MatchToken token{};
            uint16_t input_seq = 1u;
            uint32_t max_tick = 0u;
            bool ever_connected = false;
        };

        std::vector<std::unique_ptr<LiveUdpClient>> clients;
        clients.reserve(client_count);
        stratum::network::MatchTokenSigner signer(scfg.token_secret);
        const auto srv_addr = srv.server_address();

        for (uint32_t i = 0u; i < client_count; ++i) {
            auto c = std::make_unique<LiveUdpClient>();
            auto udp = std::make_unique<stratum::network::UdpTransport>();
            if (!udp->bind(stratum::network::NetAddress::loopback_v4(0u)).has_value()) {
                srv.shutdown();
                return 1;
            }
            auto cprof = prof;
            cprof.seed = prof.seed ^ (static_cast<uint64_t>(i + 1u) * 0x9e3779b97f4a7c15ULL);
            c->transport = std::make_unique<stratum::network::ImpairedTransport>(
                std::move(udp), cprof, stratum::network::ImpairmentClockMode::WallClock);
            c->token.session_id = srv.session_id();
            c->token.issued_at_ms = 1000ULL;
            c->token.expires_at_ms = 600000ULL;
            c->token.player_id = 3000u + i;
            c->token.shard_id = i % scfg.shard_count;
            c->token.skill_rating = 1200u;
            c->token.region = scfg.region;
            signer.sign(c->token);
            (void)c->client.connect_with_token(c->token, srv_addr, *c->transport, 0.0);
            clients.push_back(std::move(c));
        }

        const auto t_start = std::chrono::steady_clock::now();
        auto next_tick = t_start;
        constexpr auto kTickMs = std::chrono::milliseconds(50);
        uint32_t tick_idx = 0u;

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - t_start).count();
            if (elapsed * 1000.0 >= static_cast<double>(duration_ms)) {
                break;
            }
            if (srv.impaired_transport() != nullptr) {
                srv.impaired_transport()->pump();
            }
            for (auto& c : clients) {
                c->transport->pump();
                const uint64_t prev_rx = c->client.snapshots_received();
                c->client.poll(*c->transport, elapsed);
                if (c->client.is_connected()) c->ever_connected = true;
                if (c->client.snapshots_received() > prev_rx) {
                    if (c->client.last_server_tick() < c->max_tick) {
                        ++total_backward_snaps;
                    } else {
                        c->max_tick = c->client.last_server_tick();
                    }
                }
            }
            if (now >= next_tick) {
                next_tick += kTickMs;
                ++tick_idx;
                for (uint32_t i = 0u; i < clients.size(); ++i) {
                    auto& c = clients[i];
                    if (!c->client.is_connected()) {
                        if ((tick_idx % 2u) == 0u) {
                            (void)c->client.connect_with_token(c->token, srv_addr, *c->transport, elapsed);
                        }
                    } else {
                        if ((tick_idx % 4u) == 0u) {
                            (void)c->client.send_heartbeat(*c->transport, elapsed);
                        }
                        stratum::network::ClientInputCmd cmd{};
                        cmd.input_seq = c->input_seq++;
                        cmd.client_tick = tick_idx;
                        cmd.move_x = 5.0f * std::cos(static_cast<float>(elapsed) + static_cast<float>(i));
                        cmd.move_z = 5.0f * std::sin(static_cast<float>(elapsed) + static_cast<float>(i));
                        cmd.dt = 0.05f;
                        (void)c->client.send_input(cmd, *c->transport);
                    }
                    c->transport->pump();
                }

                srv.tick(0.05);

                if (target_net_id != 0u && tick_idx >= 6u && (tick_idx % 3u) == 0u) {
                    const double sim_rtt = std::max(0.04, prof.base_latency_ms * 0.002);
                    const double interp_d = 0.05;
                    const double rewind = std::clamp(sim_rtt * 0.5 + interp_d, 0.0, 0.5);
                    stratum::network::HistoricalPose hp{};
                    if (srv.lag_comp().sample_pose(target_net_id, srv.now_sec() - rewind, hp)) {
                        const stratum::Vec3 tp(hp.position);
                        const stratum::Vec3 orig = tp + stratum::Vec3(0.0f, 0.0f, -10.0f);
                        const stratum::Vec3 dir = stratum::normalize(tp - orig);
                        const auto hit = srv.validate_hit_raycast(orig, dir, 30.0f, sim_rtt, 0u, interp_d);
                        ++lag_comp_queries;
                        if (hit.hit && !hit.hit_world_geometry && hit.net_id == target_net_id) {
                            ++lag_comp_hits;
                        }
                    }
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }

        // Snapshot live SRTT while clients are still active, then cleanly disconnect all clients.
        // Do NOT pump stale impaired outbound queues after sending Disconnect (a delayed Connect
        // retry queued earlier under hostile latency/reordering could otherwise arrive after
        // Disconnect and re-spawn a player entity on the server).
        const double active_avg_srtt_ms = srv.stats().avg_srtt_ms;
        for (auto& c : clients) {
            if (c->ever_connected) ++connected_clients;
            total_snapshots_rx += c->client.snapshots_received();
            total_telem.merge_from(c->transport->telemetry());
            c->transport->set_profile(stratum::network::NetworkImpairmentProfile{});
            if (c->client.is_connected()) {
                (void)c->client.disconnect(*c->transport);
            }
        }
        const uint32_t expected_ambient = (target_net_id != 0u) ? 1u : 0u;
        for (int drain = 0; drain < 6; ++drain) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            srv.tick(0.05);
            if (srv.shards().total_authoritative_count() <= expected_ambient) {
                break;
            }
        }

        // Remove ambient target to verify 0 leaked player entities
        if (target_net_id != 0u) {
            (void)srv.shards().remove_entity(target_net_id);
            srv.lag_comp().remove_entity(target_net_id);
        }

        srv_stats = srv.stats();
        srv_stats.avg_srtt_ms = active_avg_srtt_ms;
        total_telem.merge_from(srv.impairment_telemetry());
        remaining_entities = srv.shards().total_authoritative_count();
        remaining_phys_bodies = srv.physics_body_count() > 0u ? (srv.physics_body_count() - (target_net_id != 0u ? 1u : 0u)) : 0u;
        remaining_lag_tracks = srv.lag_comp().tracked_entity_count();

        for (auto& c : clients) {
            c->transport->close();
        }
        clients.clear();
        srv.shutdown();
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    passed = (live_bytes == 0ULL) &&
             (connected_clients == client_count) &&
             (total_snapshots_rx >= client_count) &&
             (total_backward_snaps == 0ULL) &&
             (lag_comp_hits > 0ULL) &&
             (remaining_entities == 0u) &&
             (remaining_phys_bodies == 0u) &&
             (remaining_lag_tracks == 0u);

    if (emit_json) {
        stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
        root.set("status", stratum::scene::JsonValue(passed ? "ok" : "fail"));
        root.set("passed", stratum::scene::JsonValue(passed));
        root.set("transport", stratum::scene::JsonValue("udp"));
        root.set("profile", stratum::scene::JsonValue(std::string(stratum::network::to_string(active_preset))));
        root.set("clients_expected", stratum::scene::JsonValue(client_count));
        root.set("clients_connected", stratum::scene::JsonValue(connected_clients));
        root.set("ticks", stratum::scene::JsonValue(srv_stats.ticks_executed));
        root.set("snapshots_received", stratum::scene::JsonValue(total_snapshots_rx));
        root.set("backward_snaps", stratum::scene::JsonValue(total_backward_snaps));
        root.set("lag_comp_queries", stratum::scene::JsonValue(lag_comp_queries));
        root.set("lag_comp_hits", stratum::scene::JsonValue(lag_comp_hits));
        root.set("remaining_player_entities", stratum::scene::JsonValue(remaining_entities));
        root.set("remaining_physics_bodies", stratum::scene::JsonValue(static_cast<uint64_t>(remaining_phys_bodies)));
        root.set("remaining_lag_comp_tracks", stratum::scene::JsonValue(static_cast<uint64_t>(remaining_lag_tracks)));
        root.set("avg_srtt_ms", stratum::scene::JsonValue(srv_stats.avg_srtt_ms));
        root.set("impairment_telemetry", impairment_telemetry_to_json(total_telem));
        root.set("live_bytes", stratum::scene::JsonValue(live_bytes));

        const std::string out = stratum::scene::dump_json(root, 2);
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fputc('\n', stdout);
    } else {
        std::printf(
            "StratumNetTest | status=%s | profile=%.*s | transport=udp | clients=%u/%u | "
            "snaps=%llu | backward=%llu | lag_hits=%llu/%llu | loss=%llu | blackout=%llu | "
            "reorder=%llu | dup=%llu | avg_delay=%.1fms | p95_delay=%.1fms | "
            "leaked_ents=%u | live_bytes=%llu\n",
            passed ? "ok" : "fail",
            static_cast<int>(stratum::network::to_string(active_preset).size()),
            stratum::network::to_string(active_preset).data(),
            connected_clients,
            client_count,
            static_cast<unsigned long long>(total_snapshots_rx),
            static_cast<unsigned long long>(total_backward_snaps),
            static_cast<unsigned long long>(lag_comp_hits),
            static_cast<unsigned long long>(lag_comp_queries),
            static_cast<unsigned long long>(total_telem.dropped_loss),
            static_cast<unsigned long long>(total_telem.dropped_blackout),
            static_cast<unsigned long long>(total_telem.reordered),
            static_cast<unsigned long long>(total_telem.duplicated),
            total_telem.avg_added_delay_ms,
            total_telem.p95_added_delay_ms,
            remaining_entities,
            static_cast<unsigned long long>(live_bytes));
    }

    return passed ? 0 : 1;
}

std::vector<std::filesystem::path> discover_soak_project_plugins(const std::filesystem::path& scene_path) {
    std::vector<std::filesystem::path> found;
    if (scene_path.empty()) return found;
    std::error_code ec;
    const std::filesystem::path abs_scene = std::filesystem::weakly_canonical(scene_path, ec);
    const std::filesystem::path sdir = (!ec ? abs_scene : scene_path).parent_path();
    const std::filesystem::path pdir = sdir.parent_path();
    const std::string ext(stratum::core::os_shared_library_extension());

    auto scan_dir = [&](const std::filesystem::path& dir) {
        std::error_code lec;
        if (dir.empty() || !std::filesystem::is_directory(dir, lec)) return;
        std::vector<std::filesystem::path> hits;
        for (const auto& entry : std::filesystem::directory_iterator(dir, lec)) {
            if (!entry.is_regular_file(lec)) continue;
            if (entry.path().extension() == ext) {
                hits.push_back(entry.path());
            }
        }
        std::sort(hits.begin(), hits.end());
        for (const auto& h : hits) {
            if (std::find(found.begin(), found.end(), h) == found.end()) {
                found.push_back(h);
            }
        }
    };

    scan_dir(sdir / "plugins");
    scan_dir(pdir / "plugins");

    if (found.empty() && !pdir.empty()) {
        const std::filesystem::path self_exe = stratum::core::os_executable_path();
        if (!self_exe.empty() && self_exe.has_parent_path()) {
            const std::filesystem::path build_root = self_exe.parent_path().parent_path().parent_path();
            const std::string proj_name = pdir.filename().string();
            if (!proj_name.empty()) {
                scan_dir(build_root / "samples" / proj_name / "plugins");
                if (found.empty()) {
                    scan_dir(build_root / "samples" / proj_name);
                }
            }
        }
    }
    return found;
}

volatile std::sig_atomic_t g_soak_stop_signal = 0;

extern "C" void on_soak_stop_signal(int sig) {
    g_soak_stop_signal = 1;
    (void)std::signal(sig, SIG_DFL);
}

int cmd_soak(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    stratum::test::SoakConfig cfg{};
    cfg.frames = 600u;
    cfg.warmup_frames = 150u;
    cfg.sample_interval = 25u;
    cfg.plugin_paths = global_plugins;

    uint32_t width = 320u;
    uint32_t height = 180u;
    stratum::rhi::RhiBackendKind backend = stratum::rhi::RhiBackendKind::Auto;
    std::string backend_raw;
    stratum::rhi::VkDeviceSelection gpu_selection{};
    std::string gpu_raw;
    std::string gpu_device_raw;
    bool p3_all = false;
    bool no_auto_plugins = false;
    bool warmup_explicit = false;
    bool frames_explicit = false;
    bool hours_explicit = false;
    bool size_explicit = false;
    bool render_every_explicit = false;
    bool sample_interval_explicit = false;
    bool streaming_stress = false;
    bool gameplay_soak = false;
    stratum::test::StreamingStressConfig ss_cfg{};
    stratum::runtime::GameplaySoakConfig gp_cfg{};
    std::string json_out;
    std::string output_report_path;

    // Pre-scan for stdout JSON mode & gameplay soak flag so all logs stay strictly off stdout
    // and argument errors emit valid structured JSON when --json targets stdout.
    bool prescan_json_stdout = false;
    bool prescan_gameplay_soak = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--gameplay-soak") {
            prescan_gameplay_soak = true;
        } else if (a == "--json") {
            if (i + 1 >= argc) {
                prescan_json_stdout = true;
            } else {
                const std::string_view nxt(argv[i + 1]);
                if (nxt == "-" || nxt.starts_with("-")) {
                    prescan_json_stdout = true;
                }
            }
        }
    }
    if (prescan_json_stdout) {
        stratum::set_log_stderr_only(true);
    }

    auto fail_soak = [&](int rc, const std::string& msg) -> int {
        std::fprintf(stderr, "%s\n", msg.c_str());
        if (prescan_json_stdout) {
            stratum::scene::JsonValue err_obj = stratum::scene::JsonValue::make_object();
            err_obj.set("mode", std::string(prescan_gameplay_soak ? "gameplay_soak" : "soak"));
            err_obj.set("passed", false);
            err_obj.set("error", msg);
            err_obj.set("live_bytes", stratum::MemoryTracker::total_live_bytes());
            const std::string payload = stratum::scene::dump_json(err_obj, 2) + "\n";
            std::fwrite(payload.data(), 1u, payload.size(), stdout);
            std::fflush(stdout);
        }
        return rc;
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                (void)fail_soak(2, "Missing value for " + std::string(flag));
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_soak_usage(stdout, argv0);
            return 0;
        } else if (arg == "--gameplay-soak") {
            gameplay_soak = true;
        } else if (arg == "--hours") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.simulated_hours) || gp_cfg.simulated_hours <= 0.0) {
                return fail_soak(2, "Invalid --hours value (expected finite number > 0)");
            }
            hours_explicit = true;
        } else if (arg == "--minutes") {
            const char* v = need_val(arg);
            if (!v) return 2;
            double minutes = 0.0;
            if (!parse_f64(v, minutes) || minutes <= 0.0) {
                return fail_soak(2, "Invalid --minutes value (expected finite number > 0)");
            }
            gp_cfg.simulated_hours = minutes / 60.0;
            hours_explicit = true;
        } else if (arg == "--real-time") {
            gp_cfg.real_time = true;
        } else if (arg == "--max-late-frame-pct") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_late_frame_pct) || gp_cfg.max_late_frame_pct < 0.0) {
                return fail_soak(2, "Invalid --max-late-frame-pct value");
            }
        } else if (arg == "--max-longest-frame-ms") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_longest_frame_ms) || gp_cfg.max_longest_frame_ms < 0.0) {
                return fail_soak(2, "Invalid --max-longest-frame-ms value");
            }
        } else if (arg == "--max-rss-growth-mib-per-hour") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_rss_growth_mib_per_hour) || gp_cfg.max_rss_growth_mib_per_hour < 0.0) {
                return fail_soak(2, "Invalid --max-rss-growth-mib-per-hour value");
            }
        } else if (arg == "--max-driver-rss-drift-mib") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_driver_rss_drift_mib) || gp_cfg.max_driver_rss_drift_mib < 0.0) {
                return fail_soak(2, "Invalid --max-driver-rss-drift-mib value");
            }
            cfg.max_driver_rss_growth_mb = gp_cfg.max_driver_rss_drift_mib; // the scene soak has the same limit
        } else if (arg == "--ticks") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u64(v, gp_cfg.override_total_ticks) || gp_cfg.override_total_ticks < 2ULL) {
                return fail_soak(2, "Invalid --ticks value (expected integer >= 2)");
            }
        } else if (arg == "--warmup-ticks") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u64(v, gp_cfg.warmup_ticks)) {
                return fail_soak(2, "Invalid --warmup-ticks value");
            }
        } else if (arg == "--sample-interval-ticks") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u64(v, gp_cfg.sample_interval_ticks) || gp_cfg.sample_interval_ticks == 0ULL) {
                return fail_soak(2, "Invalid --sample-interval-ticks value (expected integer >= 1)");
            }
            sample_interval_explicit = true;
        } else if (arg == "--max-rss-drift-mib") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_rss_drift_mib) || gp_cfg.max_rss_drift_mib < 0.0) {
                return fail_soak(2, "Invalid --max-rss-drift-mib value");
            }
        } else if (arg == "--max-tracked-drift-mib") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_tracked_drift_mib) || gp_cfg.max_tracked_drift_mib < 0.0) {
                return fail_soak(2, "Invalid --max-tracked-drift-mib value");
            }
        } else if (arg == "--max-vram-drift-mib") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_vram_drift_mib) || gp_cfg.max_vram_drift_mib < 0.0) {
                return fail_soak(2, "Invalid --max-vram-drift-mib value");
            }
        } else if (arg == "--max-vram-fragmentation-pct") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_vram_fragmentation_pct) || gp_cfg.max_vram_fragmentation_pct < 0.0) {
                return fail_soak(2, "Invalid --max-vram-fragmentation-pct value");
            }
        } else if (arg == "--max-p99-ratio") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, gp_cfg.max_p99_ratio) || gp_cfg.max_p99_ratio < 0.0) {
                return fail_soak(2, "Invalid --max-p99-ratio value");
            }
        } else if (arg == "--save-cycles") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, gp_cfg.save_reload_cycles)) {
                return fail_soak(2, "Invalid --save-cycles value");
            }
        } else if (arg == "--render-every") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, gp_cfg.render_every_n_ticks)) {
                return fail_soak(2, "Invalid --render-every value");
            }
            render_every_explicit = true;
        } else if (arg == "--catastrophic-rss-limit-mib") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u64(v, gp_cfg.catastrophic_rss_limit_mib)) {
                return fail_soak(2, "Invalid --catastrophic-rss-limit-mib value");
            }
        } else if (arg == "--output-report") {
            const char* v = need_val(arg);
            if (!v) return 2;
            output_report_path = v;
        } else if (arg == "--gpu-device") {
            const char* v = need_val(arg);
            if (!v) return 2;
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                return fail_soak(2, "Invalid --gpu-device selector '" + std::string(v) + "': " + parsed.error().message);
            }
            gpu_selection = *parsed;
            gpu_device_raw = v;
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.scene_path = v;
        } else if (arg == "--partition") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.partition_path = v;
        } else if (arg == "--frames") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, cfg.frames) || cfg.frames == 0u) {
                return fail_soak(2, "Invalid --frames value");
            }
            frames_explicit = true;
            ss_cfg.frames = cfg.frames;
        } else if (arg == "--warmup") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, cfg.warmup_frames)) {
                return fail_soak(2, "Invalid --warmup value");
            }
            warmup_explicit = true;
        } else if (arg == "--sample-interval") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, cfg.sample_interval) || cfg.sample_interval == 0u) {
                return fail_soak(2, "Invalid --sample-interval value");
            }
        } else if (arg == "--width") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, width) || width == 0u) {
                return fail_soak(2, "Invalid --width value");
            }
            size_explicit = true;
        } else if (arg == "--height") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, height) || height == 0u) {
                return fail_soak(2, "Invalid --height value");
            }
            size_explicit = true;
        } else if (arg == "--backend") {
            const char* v = need_val(arg);
            if (!v) return 2;
            backend_raw = v;
            if (std::string_view(v) == "cpu") {
                backend = stratum::rhi::RhiBackendKind::Software;
            } else if (!stratum::rhi::parse_rhi_backend(v, backend)) {
                return fail_soak(2, "Invalid --backend value (expected cpu|auto|vulkan|opengl|software)");
            }
        } else if (arg == "--gpu") {
            const char* v = need_val(arg);
            if (!v) return 2;
            gpu_raw = v;
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                return fail_soak(2, "Invalid --gpu selector '" + std::string(v) + "': " + parsed.error().message);
            }
            gpu_selection = *parsed;
        } else if (arg == "--p3-all") {
            p3_all = true;
        } else if (arg == "--no-auto-plugins") {
            no_auto_plugins = true;
        } else if (arg == "--max-rss-growth-mb") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, cfg.max_rss_growth_mb) || cfg.max_rss_growth_mb < 0.0) {
                return fail_soak(2, "Invalid --max-rss-growth-mb value");
            }
        } else if (arg == "--max-rss-slope-kb-per-1k") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, cfg.max_rss_slope_kb_per_1k) || cfg.max_rss_slope_kb_per_1k < 0.0) {
                return fail_soak(2, "Invalid --max-rss-slope-kb-per-1k value");
            }
        } else if (arg == "--max-tracked-growth-kb") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, cfg.max_tracked_growth_kb) || cfg.max_tracked_growth_kb < 0.0) {
                return fail_soak(2, "Invalid --max-tracked-growth-kb value");
            }
        } else if (arg == "--max-tag-growth-kb") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, cfg.max_tag_growth_kb) || cfg.max_tag_growth_kb < 0.0) {
                return fail_soak(2, "Invalid --max-tag-growth-kb value");
            }
        } else if (arg == "--max-vram-growth-mb") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_f64(v, cfg.max_vram_growth_mb) || cfg.max_vram_growth_mb < 0.0) {
                return fail_soak(2, "Invalid --max-vram-growth-mb value");
            }
        } else if (arg == "--json") {
            if (i + 1 >= argc) {
                json_out = "-";
            } else {
                const std::string_view nxt(argv[i + 1]);
                if (nxt == "-") {
                    json_out = "-";
                    ++i;
                } else if (nxt.starts_with("-")) {
                    json_out = "-";
                } else {
                    json_out = argv[++i];
                }
            }
        } else if (arg == "--streaming-stress") {
            streaming_stress = true;
        } else if (arg == "--grid") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, ss_cfg.grid_dim) || ss_cfg.grid_dim < 2u || ss_cfg.grid_dim > 32u) {
                return fail_soak(2, "Invalid --grid value (expected 2..32)");
            }
        } else if (arg == "--budget-mb") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, ss_cfg.budget_mb)) {
                return fail_soak(2, "Invalid --budget-mb value");
            }
        } else if (arg == "--teleports") {
            const char* v = need_val(arg);
            if (!v) return 2;
            if (!parse_u32(v, ss_cfg.teleports)) {
                return fail_soak(2, "Invalid --teleports value");
            }
        } else if (arg == "--work-dir") {
            const char* v = need_val(arg);
            if (!v) return 2;
            ss_cfg.work_dir = v;
            gp_cfg.work_dir = v;
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.plugin_paths.emplace_back(v);
        } else if (!arg.starts_with("-") && cfg.scene_path.empty()) {
            cfg.scene_path = arg;
        } else {
            if (!prescan_json_stdout) {
                print_soak_usage(stderr, argv0);
            }
            return fail_soak(2, "Unknown soak option: " + std::string(arg));
        }
    }

    if (gameplay_soak) {
        if (!cfg.scene_path.empty()) {
            return fail_soak(2, "Unexpected positional argument for --gameplay-soak: " + cfg.scene_path.string());
        }
        if (frames_explicit && !hours_explicit && gp_cfg.override_total_ticks == 0ULL) {
            gp_cfg.override_total_ticks = static_cast<uint64_t>(cfg.frames);
        }
        if (warmup_explicit && gp_cfg.warmup_ticks == 3600ULL) {
            gp_cfg.warmup_ticks = static_cast<uint64_t>(cfg.warmup_frames);
        }
        if (gp_cfg.real_time) {
            if (!hours_explicit) gp_cfg.simulated_hours = 0.5;
            if (!render_every_explicit) gp_cfg.render_every_n_ticks = 1u;
            if (!sample_interval_explicit) gp_cfg.sample_interval_ticks = 1800ULL; // Every 30 seconds
            if (!size_explicit) {
                width = 1280u;
                height = 720u;
            }
        }
        if (stratum::runtime::resolve_gameplay_soak_total_ticks(gp_cfg) < 2ULL) {
            return fail_soak(
                2,
                "Requested gameplay soak duration is invalid or exceeds max_absolute_iterations (" +
                std::to_string(gp_cfg.max_absolute_iterations) + " ticks)");
        }
        gp_cfg.render_width = width;
        gp_cfg.render_height = height;

        // Resolve backend + GPU enablement + Vulkan device selection unambiguously:
        //   --gpu 0 (without --backend vulkan) -> CPU gameplay soak
        //   --gpu 1                            -> Vulkan GPU soak (honors STRATUM_VK_DEVICE if set)
        //   --backend vulkan [--gpu 0|1|sel]   -> Vulkan GPU soak
        //   --backend software                 -> Software RHI gameplay soak
        //   --backend cpu                      -> Pure CPU gameplay soak
        bool want_gpu = false;
        if (!gpu_device_raw.empty()) {
            want_gpu = true;
            gp_cfg.gpu_selector = gpu_device_raw;
        }
        if (backend_raw == "vulkan") {
            want_gpu = true;
            gp_cfg.backend = "vulkan";
            if (!gpu_raw.empty() && gpu_raw != "1" && gp_cfg.gpu_selector.empty()) {
                gp_cfg.gpu_selector = gpu_raw;
            }
        } else if (backend_raw == "software") {
            if (gpu_raw == "1" || !gpu_device_raw.empty()) {
                return fail_soak(2, "Conflicting options: --backend software cannot be combined with --gpu 1");
            }
            want_gpu = false;
            gp_cfg.backend = "software";
        } else if (backend_raw == "cpu") {
            if (gpu_raw == "1" || !gpu_device_raw.empty()) {
                return fail_soak(2, "Conflicting options: --backend cpu cannot be combined with --gpu 1");
            }
            want_gpu = false;
            gp_cfg.backend = "cpu";
        } else if (backend_raw == "opengl") {
            return fail_soak(2, "Gameplay soak supports --backend cpu|software|vulkan (not opengl)");
        } else {
            // --backend omitted or auto
            if (gpu_raw == "1") {
                want_gpu = true;
                gp_cfg.backend = "vulkan";
            } else if (gpu_raw == "0" || gpu_raw.empty()) {
                gp_cfg.backend = want_gpu ? "vulkan" : "cpu";
            } else {
                want_gpu = true;
                gp_cfg.backend = "vulkan";
                if (gp_cfg.gpu_selector.empty()) {
                    gp_cfg.gpu_selector = gpu_raw;
                }
            }
        }
        gp_cfg.enable_gpu = want_gpu;

#if defined(STRATUM_NO_VULKAN)
        if (want_gpu) {
            return fail_soak(2, "Vulkan GPU gameplay soak is unavailable in CPU-only build");
        }
#endif

        const bool emit_stdout_json = (json_out == "-");
        const std::string report_file = !output_report_path.empty()
            ? output_report_path
            : ((!json_out.empty() && json_out != "-") ? json_out : std::string());
        gp_cfg.progress_report_path = report_file;

        // A long run is often stopped by hand or by a job system. Let it finish its tick and write its report; a second
        // signal ends the program at once.
        stratum::runtime::GameplaySoakHooks gp_hooks{};
        gp_hooks.stop_requested = [] { return g_soak_stop_signal != 0; };
        g_soak_stop_signal = 0;
        const auto previous_int = std::signal(SIGINT, on_soak_stop_signal);
        const auto previous_term = std::signal(SIGTERM, on_soak_stop_signal);
        auto res = want_gpu
            ? stratum::runtime::run_gameplay_soak_gpu(gp_cfg, std::move(gp_hooks))
            : stratum::runtime::run_gameplay_soak(gp_cfg, std::move(gp_hooks));
        if (previous_int != SIG_ERR) (void)std::signal(SIGINT, previous_int);
        if (previous_term != SIG_ERR) (void)std::signal(SIGTERM, previous_term);
        if (!res) {
            return fail_soak(1, "Gameplay soak failed: " + res.error().message);
        }
        const stratum::runtime::GameplaySoakReport& grep = *res;

        if (!report_file.empty()) {
            if (auto wst = stratum::runtime::write_gameplay_soak_report_json(report_file, grep); !wst) {
                return fail_soak(1, "Failed writing gameplay soak report: " + wst.error().message);
            }
        }

        if (emit_stdout_json) {
            const std::string payload = stratum::runtime::format_gameplay_soak_report_json(grep, 2) + "\n";
            std::fwrite(payload.data(), 1u, payload.size(), stdout);
            std::fflush(stdout);
        } else {
            std::printf(
                "StratumGameplaySoak | backend=%s%s%s | hours=%.3f (%llu ticks, wall=%.2fs) | "
                "rss=%.2f->%.2fMiB (drift=%.2fMiB, engine_heap=%+.2fMiB) | tracked=%.3f->%.3fMiB (drift=%.4fMiB) | "
                "vram=%.2f->%.2fMiB (drift=%.2fMiB, frag=%.2f%%, slabs=%u, pools=%u) | "
                "p99=%.4f->%.4fms (ratio=%.3fx) | ecs_recycled=%llu phys_wraps=%llu | "
                "saves=%llu stream_in=%llu stream_out=%llu waves=%llu undo=%llu renders=%llu | "
                "vvl=%llu sync=%llu nan=%llu live_bytes=%llu | status=%s\n",
                grep.backend.c_str(),
                grep.gpu_device_name.empty() ? "" : " on ",
                grep.gpu_device_name.c_str(),
                grep.simulated_hours,
                static_cast<unsigned long long>(grep.total_ticks),
                grep.wall_elapsed_sec,
                grep.drift.early_rss_mib,
                grep.drift.late_rss_mib,
                grep.drift.rss_drift_mib,
                grep.drift.cpp_heap_drift_mib,
                grep.drift.early_tracked_mib,
                grep.drift.late_tracked_mib,
                grep.drift.tracked_drift_mib,
                grep.drift.early_vram_mib,
                grep.drift.late_vram_mib,
                grep.drift.vram_drift_mib,
                grep.drift.peak_vram_fragmentation_pct,
                grep.drift.peak_gpu_slab_count,
                grep.drift.peak_gpu_descriptor_pool_count,
                grep.drift.early_p99_tick_ms,
                grep.drift.late_p99_tick_ms,
                grep.drift.p99_degradation_ratio,
                static_cast<unsigned long long>(grep.drift.total_ecs_recycled),
                static_cast<unsigned long long>(grep.drift.physics_generation_wraps),
                static_cast<unsigned long long>(grep.save_reload_cycles),
                static_cast<unsigned long long>(grep.stream_cell_loads),
                static_cast<unsigned long long>(grep.stream_cell_unloads),
                static_cast<unsigned long long>(grep.combat_waves_completed),
                static_cast<unsigned long long>(grep.undo_redo_cycles),
                static_cast<unsigned long long>(grep.rendered_frames),
                static_cast<unsigned long long>(grep.vvl_error_count),
                static_cast<unsigned long long>(grep.vvl_sync_error_count),
                static_cast<unsigned long long>(grep.nan_count),
                static_cast<unsigned long long>(grep.drift.leaked_bytes_after_teardown),
                grep.passed ? "PASS" : "FAIL");
            if (const auto& rt = grep.real_time; rt.enabled) {
                std::printf(
                    "RealTime | %.1f Hz for %.1f s | late=%llu of %llu frames (%.3f%%) | longest=%.2fms | "
                    "frame p50=%.2f p95=%.2f p99=%.2fms | slow_gpu=%.3f%% longest_gpu=%.2fms | lost=%.1fms | "
                    "rss_growth=%s\n",
                    rt.target_hz, rt.frames.elapsed_sec,
                    static_cast<unsigned long long>(rt.frames.late_frames),
                    static_cast<unsigned long long>(rt.frames.frames), rt.late_frame_pct,
                    rt.frames.longest_frame_ms, rt.frames.p50_frame_ms, rt.frames.p95_frame_ms, rt.frames.p99_frame_ms,
                    rt.slow_gpu_frame_pct, rt.frames.longest_gpu_frame_ms, rt.frames.lost_ms,
                    rt.rss_growth_judged ? (std::to_string(rt.rss_growth_mib_per_hour) + " MiB/h").c_str()
                                         : "run too short to judge");
            }
        }

        if (!grep.passed) {
            std::fprintf(stderr, "StratumGameplaySoak FAILED (%zu violations):\n", grep.violations.size());
            for (const std::string& v : grep.violations) {
                std::fprintf(stderr, "  [FAIL] %s\n", v.c_str());
            }
            return 1;
        }
        return 0;
    }

    if (streaming_stress) {
        if (!frames_explicit) {
            ss_cfg.frames = 180u;
        }
        const bool json_to_stdout = (json_out == "-");
        if (json_to_stdout) {
            stratum::set_log_stderr_only(true);
        }

#if defined(STRATUM_NO_VULKAN)
        if (!gpu_selection.is_empty()) {
            std::fprintf(stderr, "Vulkan GPU selector '--gpu %s' is unavailable in CPU-only build\n",
                         gpu_selection.describe().c_str());
            return 2;
        }
        if (backend != stratum::rhi::RhiBackendKind::Auto &&
            backend != stratum::rhi::RhiBackendKind::Software) {
            std::fprintf(stderr, "CPU-only soak only supports '--backend software' or '--backend auto'\n");
            return 2;
        }
        backend = stratum::rhi::RhiBackendKind::Software;
#endif

        stratum::test::StreamingStressReport srep{};
        if (backend == stratum::rhi::RhiBackendKind::Software) {
            ss_cfg.backend_name = "software";
            auto res = stratum::test::run_cpu_streaming_stress(ss_cfg);
            if (!res) {
                std::fprintf(stderr, "Streaming stress failed: %s\n", res.error().message.c_str());
                return 1;
            }
            srep = std::move(*res);
        } else {
#if !defined(STRATUM_NO_VULKAN)
            ss_cfg.backend_name = (backend == stratum::rhi::RhiBackendKind::Auto)
                ? std::string("vulkan")
                : std::string(stratum::rhi::to_string(backend));

            const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
            const std::filesystem::path base_parent =
                ss_cfg.work_dir.empty() ? stratum::core::os_temp_dir() : ss_cfg.work_dir;
            const std::filesystem::path world_dir =
                base_parent / ("stratum_stream_gpu_" + std::to_string(stratum::core::os_pid()) + "_" + std::to_string(ns));
            struct DirCleanup {
                std::filesystem::path dir;
                ~DirCleanup() noexcept {
                    std::error_code ec;
                    std::filesystem::remove_all(dir, ec);
                }
            } dir_cleanup{world_dir};

            auto wres = stratum::test::generate_streaming_stress_world(world_dir, ss_cfg);
            if (!wres) {
                std::fprintf(stderr, "Streaming stress world generation failed: %s\n",
                             wres.error().message.c_str());
                return 1;
            }
            const auto winfo = std::move(*wres);

            srep.backend = ss_cfg.backend_name;
            srep.grid_dim = std::clamp(ss_cfg.grid_dim, 2u, 32u);
            srep.total_cells = winfo.total_cells;
            srep.frames = ss_cfg.frames;
            srep.teleports = ss_cfg.teleports;
            srep.budget_mb = ss_cfg.budget_mb;
            srep.total_dataset_bytes = winfo.total_dataset_bytes;
            std::vector<double> frame_times_ms;
            frame_times_ms.reserve(ss_cfg.frames + 64u);
            std::string run_err;

            {
                stratum::runtime::EngineRuntime rt;
                stratum::runtime::RuntimeConfig rcfg{};
                rcfg.headless = true;
                rcfg.enable_renderer = true;
                rcfg.backend = backend;
                rcfg.device_selection = gpu_selection;
                rcfg.width = width;
                rcfg.height = height;
                rcfg.enable_audio = false;
                rcfg.headless_audio = true;
                rcfg.enable_animation = false;
                rcfg.enable_ai = false;
                rcfg.enable_scripts = false;
                rcfg.enable_particles = false;
                rcfg.enable_cloth_hair = false;
                rcfg.enable_ui = false;
                rcfg.enable_job_system = true;
                rcfg.streaming_upload_budget_bytes_per_frame = 4ULL * 1024ULL * 1024ULL;
                rcfg.scene_path = winfo.base_scene_path;
                if (auto st = rt.init(rcfg); !st) {
                    std::fprintf(stderr, "Streaming stress runtime init failed: %s\n",
                                 st.error().message.c_str());
                    return 1;
                }
                if (rt.renderer().is_initialized()) {
                    srep.backend = std::string(rt.renderer().active_backend_name());
                    if (!rt.renderer().config().enable_bindless_textures) {
                        auto rmod = rt.renderer().config();
                        rmod.enable_bindless_textures = true;
                        (void)rt.renderer().set_config(rmod);
                    }
                }

                if (ss_cfg.budget_mb > 0u) {
                    const uint64_t hard_b = static_cast<uint64_t>(ss_cfg.budget_mb) * 1024ULL * 1024ULL;
                    stratum::assets::ResidencyBudgetConfig bcfg{};
                    bcfg.cpu_soft_budget_bytes = (hard_b * 3ULL) / 4ULL;
                    bcfg.cpu_hard_budget_bytes = hard_b;
                    bcfg.gpu_soft_budget_bytes = (hard_b * 3ULL) / 4ULL;
                    bcfg.gpu_hard_budget_bytes = hard_b;
                    bcfg.max_async_loads_in_flight = ss_cfg.max_async_loads_in_flight;
                    bcfg.max_evictions_per_frame = 8u;
                    bcfg.min_frames_before_evict = 1u;
                    bcfg.thrash_window_frames = 12u;
                    rt.assets().set_residency_budget(bcfg);
                }

                stratum::runtime::WorldStreamerConfig wcfg{};
                wcfg.auto_evict_on_unload = true;
                wcfg.deterministic_sync = ss_cfg.deterministic_sync;
                if (auto attach_st = rt.attach_world_partition(winfo.manifest_path, wcfg); !attach_st) {
                    run_err = "attach_world_partition failed: " + attach_st.error().message;
                } else {
                    auto* ws = rt.world_streamer();
                    const float cs = ss_cfg.cell_size_m;
                    const float world_span = static_cast<float>(srep.grid_dim) * cs;
                    const float eff_unload_r = std::max(ss_cfg.unload_radius_m, ss_cfg.load_radius_m + 2.0f);
                    const float eff_hlod_r = (ss_cfg.hlod_radius_m > 0.0f)
                        ? std::max(ss_cfg.hlod_radius_m, eff_unload_r + 4.0f) : 0.0f;
                    const float far_park = -(std::max(eff_unload_r, eff_hlod_r) + cs * 4.0f);
                    const stratum::Vec3 far_park_pos(far_park, 2.0f, far_park);
                    const bool small_grid = (world_span <= eff_unload_r * 2.5f);

                    // Baseline VRAM before streaming cells
                    (void)rt.step_frame(1.0f / 60.0f);
                    stratum::render::FrameStats base_fs{};
                    if (rt.renderer().is_initialized()) {
                        (void)rt.flush_and_readback_stats(base_fs);
                    }
                    const uint64_t baseline_vram = rt.renderer().is_initialized()
                        ? rt.renderer().vram_stats().tracked_used_bytes : 0ULL;

                    auto step_at = [&](stratum::Vec3 pos) -> stratum::Status {
                        const auto t0 = std::chrono::steady_clock::now();
                        ws->set_primary_source(pos);
                        if (auto ws_st = ws->update(); !ws_st) return ws_st;
                        if (auto rf_st = rt.step_frame(1.0f / 60.0f); !rf_st) return std::unexpected(rf_st.error());
                        if (rt.renderer().is_initialized()) {
                            const uint64_t cur_vram = rt.renderer().vram_stats().tracked_used_bytes;
                            if (cur_vram > baseline_vram) {
                                srep.peak_vram_delta_bytes =
                                    std::max(srep.peak_vram_delta_bytes, cur_vram - baseline_vram);
                            }
                        }
                        const auto t1 = std::chrono::steady_clock::now();
                        frame_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                        return {};
                    };

                    const uint32_t tp_count = std::max(1u, ss_cfg.teleports);
                    for (uint32_t tp = 0u; tp < tp_count && run_err.empty(); ++tp) {
                        const uint32_t cx = (tp * 5u + (tp % 2u) * (srep.grid_dim - 1u)) % srep.grid_dim;
                        const uint32_t cz = (tp * 3u + ((tp / 2u) % 2u) * (srep.grid_dim - 1u)) % srep.grid_dim;
                        const stratum::Vec3 pos = (small_grid && (tp % 2u) == 1u)
                            ? far_park_pos
                            : stratum::Vec3((static_cast<float>(cx) + 0.5f) * cs, 2.0f,
                                            (static_cast<float>(cz) + 0.5f) * cs);
                        const uint32_t dwell = ((tp % 3u) == 0u) ? 1u : 4u;
                        for (uint32_t d = 0u; d < dwell; ++d) {
                            if (auto st = step_at(pos); !st) { run_err = st.error().message; break; }
                        }
                        if (run_err.empty() && (tp % 3u) != 0u) {
                            if (auto st = ws->flush_pending(true); !st) run_err = st.error().message;
                        }
                    }

                    if (run_err.empty() && ss_cfg.inject_corrupt_cell && !winfo.corrupt_target_path.empty()) {
                        if (auto st = step_at(far_park_pos); !st) {
                            run_err = st.error().message;
                        }
                        if (run_err.empty()) {
                            if (auto st = ws->flush_pending(true); !st) run_err = st.error().message;
                        }
                        if (run_err.empty()) {
                            std::ofstream ofs(winfo.corrupt_target_path, std::ios::binary | std::ios::trunc);
                            ofs << "scene \"BrokenGpuCell\" { entity \"Bad\" { pos: [nan_tok, 0, 0] } \n";
                            const stratum::Vec3 cpos(
                                (static_cast<float>(winfo.corrupt_target_coord.x) + 0.5f) * cs,
                                2.0f,
                                (static_cast<float>(winfo.corrupt_target_coord.z) + 0.5f) * cs);
                            for (uint32_t f = 0u; f < 3u && run_err.empty(); ++f) {
                                if (auto st = step_at(cpos); !st) run_err = st.error().message;
                            }
                            if (run_err.empty()) (void)ws->flush_pending(true);
                            if (run_err.empty()) {
                                (void)stratum::scene::save_stscene(
                                    winfo.corrupt_target_path, winfo.corrupt_target_valid_doc);
                                ws->retry_failed_cells();
                                if (auto st = step_at(cpos); !st) run_err = st.error().message;
                                if (run_err.empty()) (void)ws->flush_pending(true);
                            }
                        }
                    }

                    while (run_err.empty() && frame_times_ms.size() < ss_cfg.frames) {
                        const float t = static_cast<float>(frame_times_ms.size()) /
                                        static_cast<float>(std::max(1u, ss_cfg.frames));
                        const float px = std::clamp(t * world_span, cs * 0.5f, world_span - cs * 0.5f);
                        const float pz = std::clamp((0.5f + 0.45f * std::sin(t * 12.56637f)) * world_span,
                                                    cs * 0.5f, world_span - cs * 0.5f);
                        if (auto st = step_at(stratum::Vec3(px, 2.0f, pz)); !st) {
                            run_err = st.error().message;
                        }
                    }

                    if (run_err.empty()) {
                        (void)ws->flush_pending(true);
                        for (uint32_t s = 0u; s < 3u; ++s) {
                            (void)rt.step_frame(1.0f / 60.0f);
                        }
                        const auto wss = ws->stats();
                        const auto rs = rt.assets().residency_stats();
                        srep.cells_loaded = wss.total_cells_committed;
                        srep.cells_unloaded = wss.total_cells_unloaded;
                        srep.loads_dispatched = wss.total_loads_dispatched;
                        srep.cancellations = wss.total_loads_cancelled;
                        srep.hlod_swaps = wss.total_hlod_swaps;
                        srep.failed_loads = wss.total_failed_loads;
                        srep.corrupt_cell_recoveries = wss.total_corrupt_recoveries;
                        srep.asset_dedup_hits = wss.total_asset_dedup_hits;
                        srep.peak_cpu_residency_bytes = rs.cpu_peak_bytes;
                        srep.peak_gpu_residency_bytes = rs.gpu_peak_bytes;
                        srep.final_cpu_residency_bytes = rs.cpu_used_bytes;
                        srep.final_gpu_residency_bytes = rs.gpu_used_bytes;
                        srep.evictions_total = rs.evictions_total;
                        srep.reloads_total = rs.reloads_total;
                        srep.thrash_warnings = rs.thrash_warnings;
                        srep.budget_overrun_frames = rs.budget_overrun_frames;
                    }
                }
                rt.shutdown();
            }

            if (!run_err.empty()) {
                srep.violations.push_back(run_err);
            }
            stratum::test::finalize_streaming_stress_report(
                srep, ss_cfg, frame_times_ms, stratum::MemoryTracker::total_live_bytes());
#endif
        }

        if (json_to_stdout) {
            const std::string payload = stratum::test::format_streaming_stress_report_json(srep, 2);
            std::fwrite(payload.data(), 1u, payload.size(), stdout);
            std::fputc('\n', stdout);
            std::fflush(stdout);
        } else {
            if (!json_out.empty()) {
                if (auto wst = stratum::test::write_streaming_stress_report_json(json_out, srep); !wst) {
                    std::fprintf(stderr, "Failed writing streaming stress JSON: %s\n", wst.error().message.c_str());
                    return 1;
                }
            }
            std::printf(
                "StratumStreamingStress | backend=%s | grid=%ux%u (%u cells) | frames=%u | "
                "loaded=%llu unloaded=%llu cxl=%llu hlod_swaps=%llu corrupt_rec=%llu dedup=%llu | "
                "peak_cpu=%.2fMB peak_gpu=%.2fMB evict=%llu thrash=%llu | "
                "frame_ms p95=%.3f p99=%.3f | live_bytes=%llu | status=%s\n",
                srep.backend.c_str(),
                srep.grid_dim, srep.grid_dim, srep.total_cells,
                srep.frames,
                static_cast<unsigned long long>(srep.cells_loaded),
                static_cast<unsigned long long>(srep.cells_unloaded),
                static_cast<unsigned long long>(srep.cancellations),
                static_cast<unsigned long long>(srep.hlod_swaps),
                static_cast<unsigned long long>(srep.corrupt_cell_recoveries),
                static_cast<unsigned long long>(srep.asset_dedup_hits),
                static_cast<double>(srep.peak_cpu_residency_bytes) / (1024.0 * 1024.0),
                static_cast<double>(srep.peak_gpu_residency_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(srep.evictions_total),
                static_cast<unsigned long long>(srep.thrash_warnings),
                srep.p95_frame_ms,
                srep.p99_frame_ms,
                static_cast<unsigned long long>(srep.leaked_bytes_after_teardown),
                srep.passed ? "PASS" : "FAIL");
            for (const std::string& v : srep.violations) {
                std::fprintf(stderr, "  VIOLATION: %s\n", v.c_str());
            }
        }
        return srep.passed ? 0 : 1;
    }

    if (cfg.scene_path.empty()) {
        std::fprintf(stderr, "Missing required --scene <path>\n");
        print_soak_usage(stderr, argv0);
        return 2;
    }

    if (cfg.frames < 2u) {
        std::fprintf(stderr, "Invalid --frames value: must be >= 2 (got %u)\n", cfg.frames);
        return 2;
    }
    if (warmup_explicit && cfg.warmup_frames >= cfg.frames) {
        std::fprintf(stderr, "Invalid --warmup value: must be < --frames (got warmup=%u, frames=%u)\n",
                     cfg.warmup_frames, cfg.frames);
        return 2;
    }

    const bool json_to_stdout = (json_out == "-");
    if (json_to_stdout) {
        stratum::set_log_stderr_only(true);
    }

    if (!warmup_explicit && cfg.warmup_frames >= cfg.frames) {
        cfg.warmup_frames = cfg.frames / 4u;
    }
    if (cfg.plugin_paths.empty() && !no_auto_plugins) {
        cfg.plugin_paths = discover_soak_project_plugins(cfg.scene_path);
    }

    // Scale & bound churn intervals cleanly so every category runs repeatedly without unbounded gaps
    cfg.save_restore_interval = std::clamp<uint32_t>(cfg.frames / 4u, 50u, 250u);
    cfg.scene_reload_interval = std::clamp<uint32_t>(cfg.frames / 3u, 75u, 400u);
    cfg.asset_evict_interval = std::clamp<uint32_t>(cfg.frames / 5u, 40u, 100u);
    cfg.gpu_churn_interval = std::clamp<uint32_t>(cfg.frames / 5u, 40u, 120u);

    stratum::test::SoakReport rep{};

#if defined(STRATUM_NO_VULKAN)
    (void)p3_all;
    if (!gpu_selection.is_empty()) {
        std::fprintf(stderr, "Vulkan GPU selector '--gpu %s' is unavailable in CPU-only build\n",
                     gpu_selection.describe().c_str());
        return 2;
    }
    if (backend != stratum::rhi::RhiBackendKind::Auto &&
        backend != stratum::rhi::RhiBackendKind::Software) {
        std::fprintf(stderr, "CPU-only soak only supports '--backend software' or '--backend auto'\n");
        return 2;
    }
    backend = stratum::rhi::RhiBackendKind::Software;
#endif

    if (backend == stratum::rhi::RhiBackendKind::Software) {
        cfg.backend_name = "software";
        cfg.check_vram = false;

        stratum::rhi::SoftwareRhiBackend sw_rhi;
        stratum::rhi::RhiDeviceConfig sw_cfg{};
        sw_cfg.preferred_backend = stratum::rhi::RhiBackendKind::Software;
        sw_cfg.headless = true;
        sw_cfg.width = width;
        sw_cfg.height = height;
        sw_cfg.shadow_map_size = 256u;
        if (auto st = sw_rhi.init(sw_cfg); !st) {
            std::fprintf(stderr, "Software RHI init failed: %s\n", st.error().message.c_str());
            return 1;
        }

        stratum::test::SoakHostHooks hooks{};
        hooks.on_after_step = [&](stratum::runtime::SimulationSession& sim, uint32_t f) -> stratum::Status {
            if ((f % 15u) == 0u || f + 1u == cfg.frames) {
                auto rres = sw_rhi.render_world(sim.world(), sim.assets());
                if (!rres) return std::unexpected(rres.error());
            }
            return {};
        };
        hooks.on_shutdown = [&]() { sw_rhi.shutdown(); };

        auto res = stratum::test::run_cpu_soak(cfg, std::move(hooks));
        sw_rhi.shutdown();
        if (!res) {
            std::fprintf(stderr, "Soak failed: %s\n", res.error().message.c_str());
            return 1;
        }
        rep = std::move(*res);
    } else {
#if !defined(STRATUM_NO_VULKAN)
        cfg.backend_name = (backend == stratum::rhi::RhiBackendKind::Auto)
            ? std::string("vulkan")
            : std::string(stratum::rhi::to_string(backend));
        cfg.check_vram = (backend == stratum::rhi::RhiBackendKind::Auto ||
                          backend == stratum::rhi::RhiBackendKind::Vulkan);

        stratum::test::SoakAnalyzer analyzer;
        analyzer.begin(cfg);
        std::string run_error;

        {
            stratum::runtime::EngineRuntime rt;
            stratum::runtime::RuntimeConfig rcfg{};
            rcfg.headless = true;
            rcfg.enable_renderer = true;
            rcfg.backend = backend;
            rcfg.device_selection = gpu_selection;
            rcfg.width = width;
            rcfg.height = height;
            rcfg.nextgen = p3_all;
            if (p3_all) {
                rcfg.enable_ddgi = true;
                rcfg.enable_virtual_geometry = true;
                rcfg.prefer_mesh_shaders = true;
                rcfg.enable_virtual_texturing = true;
                rcfg.enable_ray_tracing = true;
                rcfg.rt_shadows = true;
                rcfg.rt_reflections = true;
                rcfg.rt_gi = true;
                rcfg.enable_upscaling = true;
                rcfg.upscaler_backend = stratum::render::UpscalerBackend::Auto;
                rcfg.upscaler_quality = stratum::render::UpscalerQuality::Quality;
                rcfg.enable_cloth_hair = true;
                rcfg.enable_atmosphere = true;
                rcfg.enable_volumetric_clouds = true;
            } else {
                rcfg.enable_cloth_hair = cfg.enable_cloth_hair_churn;
            }
            rcfg.enable_audio = true;
            rcfg.headless_audio = true;
            rcfg.enable_animation = true;
            rcfg.enable_ai = true;
            rcfg.enable_scripts = true;
            rcfg.enable_particles = true;
            rcfg.enable_ui = cfg.enable_ui_churn;
            rcfg.enable_job_system = true;
            rcfg.auto_step_character_controllers = true;
            rcfg.auto_step_crowd = true;
            rcfg.defer_input_begin_frame = true;
            rcfg.plugin_paths = cfg.plugin_paths;
            rcfg.scene_path = cfg.scene_path;

            if (auto st = rt.init(rcfg); !st) {
                std::fprintf(stderr, "Soak runtime init failed: %s\n", st.error().message.c_str());
                return 1;
            }
            rt.set_rng_seed(0x50A4C110ULL);
            if (rt.renderer().is_initialized()) {
                cfg.backend_name = std::string(rt.renderer().active_backend_name());
                cfg.check_vram = (rt.renderer().active_backend() == stratum::rhi::RhiBackendKind::Vulkan);
                cfg.gpu_is_software = cfg.check_vram && rt.renderer().context().is_initialized() &&
                    rt.renderer().context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
                analyzer.begin(cfg);
            }

            stratum::test::SoakHostHooks hooks{};
            hooks.capture_save = [&]() { return rt.capture_save_data({}); };
            hooks.apply_save = [&](const stratum::scene::SaveGameData& s) { return rt.apply_save_data(s); };
            hooks.reload_scene = [&](const std::filesystem::path& sp, stratum::runtime::SceneTransitionMode m) {
                return rt.load_scene_transactional(sp, m);
            };
            hooks.on_assets_evicted = [&](const stratum::assets::AssetRegistry& reg) {
                if (rt.renderer().is_initialized()) {
                    (void)rt.renderer().evict_unused_textures(reg);
                    (void)rt.renderer().evict_unused_meshes(reg);
                }
            };
            bool in_alt_gpu_config = false;
            auto restore_baseline_gpu_config = [&]() -> stratum::Status {
                if (!in_alt_gpu_config || !rt.renderer().is_initialized()) return {};
                stratum::render::RendererConfig base_cfg = rt.renderer().config();
                base_cfg.width = width;
                base_cfg.height = height;
                if (base_cfg.enable_upscaling) {
                    base_cfg.upscaler_quality = stratum::render::UpscalerQuality::Quality;
                }
                if (auto st = rt.renderer().set_config(base_cfg); !st) return st;
                in_alt_gpu_config = false;
                return {};
            };
            hooks.on_gpu_churn = [&](uint32_t /*cycle*/) -> stratum::Status {
                if (!rt.renderer().is_initialized()) return {};
                stratum::render::RendererConfig next_cfg = rt.renderer().config();
                in_alt_gpu_config = !in_alt_gpu_config;
                next_cfg.width = in_alt_gpu_config ? std::max(160u, (width * 3u) / 2u) : width;
                next_cfg.height = in_alt_gpu_config ? std::max(90u, (height * 3u) / 2u) : height;
                if (next_cfg.enable_upscaling) {
                    next_cfg.upscaler_quality = in_alt_gpu_config
                        ? stratum::render::UpscalerQuality::Balanced
                        : stratum::render::UpscalerQuality::Quality;
                }
                return rt.renderer().set_config(next_cfg);
            };

            stratum::test::SoakChurnDriver driver;
            if (auto dst = driver.attach(rt.sim_session(), cfg, hooks); !dst) {
                run_error = "SoakChurnDriver attach failed: " + dst.error().message;
            } else {
                const uint32_t sample_every = std::max(1u, cfg.sample_interval);
                const uint32_t warmup_churn_1 = (cfg.warmup_frames > 4u) ? (cfg.warmup_frames / 4u) : 0u;
                const uint32_t warmup_churn_2 = (cfg.warmup_frames > 4u) ? (cfg.warmup_frames / 2u) : 0u;
                const uint32_t warmup_gpu_3 = (cfg.warmup_frames > 4u) ? ((3u * cfg.warmup_frames) / 4u) : 0u;

                for (uint32_t f = 0u; f < cfg.frames; ++f) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool at_warmup_boundary = (f == cfg.warmup_frames);
                    const bool at_interval = (f > cfg.warmup_frames) && (((f - cfg.warmup_frames) % sample_every) == 0u);
                    const bool at_final = (f + 1u == cfg.frames);
                    const bool is_sample_frame = at_warmup_boundary || at_interval || at_final;

                    const bool force_warmup = (cfg.warmup_frames > 4u && (f == warmup_churn_1 || f == warmup_churn_2));
                    if (auto cst = driver.run_frame_churn(f, force_warmup); !cst) {
                        run_error = "Soak churn failed at frame " + std::to_string(f) + ": " + cst.error().message;
                        break;
                    }
                    if (cfg.warmup_frames > 4u && f == warmup_gpu_3 && hooks.on_gpu_churn) {
                        // Complete an extra resize round-trip during warmup so Vulkan driver page pools stabilize
                        if (auto gst = hooks.on_gpu_churn(0u); !gst) {
                            run_error = "Soak warmup GPU churn failed: " + gst.error().message;
                            break;
                        }
                    }
                    if ((is_sample_frame || (cfg.warmup_frames > 4u && f == warmup_gpu_3 + 2u)) && in_alt_gpu_config) {
                        if (auto rst = restore_baseline_gpu_config(); !rst) {
                            run_error = "Soak baseline GPU restore failed at frame " + std::to_string(f) + ": " + rst.error().message;
                            break;
                        }
                    }
                    if (auto sres = rt.step_frame(cfg.fixed_dt); !sres) {
                        run_error = "Soak step_frame failed at frame " + std::to_string(f) + ": " + sres.error().message;
                        break;
                    }
                    if (cfg.nan_audit_interval > 0u &&
                        ((f % cfg.nan_audit_interval) == 0u || f + 1u == cfg.frames)) {
                        analyzer.add_nan_count(driver.audit_finite());
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    analyzer.record_frame_time_ms(
                        f, std::chrono::duration<double, std::milli>(t1 - t0).count());

                    if (is_sample_frame) {
                        driver.cleanup_transient_state();
                        uint64_t vu = 0ULL;
                        uint64_t vp = 0ULL;
                        if (rt.renderer().is_initialized()) {
                            stratum::render::FrameStats fs_read{};
                            (void)rt.flush_and_readback_stats(fs_read);
                            const auto vs = rt.renderer().vram_stats();
                            vu = vs.tracked_used_bytes;
                            vp = vs.tracked_peak_bytes;
                        }
                        analyzer.record_sample(
                            f, static_cast<uint32_t>(rt.world().alive_count()), vu, vp);
                    }
                }
                analyzer.set_churn_counts(driver.counts());
                driver.detach();
            }
            rt.shutdown();
        }

        if (!run_error.empty()) {
            analyzer.add_violation(run_error);
        }
        rep = analyzer.finalize(stratum::MemoryTracker::total_live_bytes());
#endif
    }

    if (json_to_stdout) {
        const std::string payload = stratum::test::format_soak_report_json(rep, 2);
        std::fwrite(payload.data(), 1u, payload.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    } else {
        if (!json_out.empty()) {
            if (auto wst = stratum::test::write_soak_report_json(json_out, rep); !wst) {
                std::fprintf(stderr, "Failed writing soak report JSON: %s\n", wst.error().message.c_str());
                return 1;
            }
        }
        std::printf(
            "StratumSoak | scene=%s | backend=%s | frames=%u (warmup=%u) | "
            "rss=%.2f->%.2fMB (growth=%.2fMB, slope=%.2fKiB/1k) | "
            "tracked=%.1f->%.1fKiB (slope=%.2fKiB/1k) | vram=%.2f->%.2fMB | "
            "frame_ms avg=%.3f p95=%.3f p99=%.3f max=%.3f | nan=%llu | "
            "leaked=%llu | status=%s\n",
            rep.scene.c_str(),
            rep.backend.c_str(),
            rep.frames,
            rep.warmup_frames,
            rep.warmup_rss_mb,
            rep.final_rss_mb,
            rep.rss_growth_mb,
            rep.rss_slope_kb_per_1k_frames,
            rep.warmup_tracked_kb,
            rep.final_tracked_kb,
            rep.tracked_slope_kb_per_1k_frames,
            rep.warmup_vram_mb,
            rep.final_vram_mb,
            rep.avg_frame_ms,
            rep.p95_frame_ms,
            rep.p99_frame_ms,
            rep.max_frame_ms,
            static_cast<unsigned long long>(rep.nan_count),
            static_cast<unsigned long long>(rep.leaked_bytes_after_teardown),
            rep.passed ? "PASS" : "FAIL");
    }

    if (!rep.passed) {
        std::fprintf(stderr, "StratumSoak FAILED (%zu violations):\n", rep.violations.size());
        for (const std::string& v : rep.violations) {
            std::fprintf(stderr, "  [FAIL] %s\n", v.c_str());
        }
        return 1;
    }
    return 0;
}

int cmd_visual_test(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path manifest_path;
    std::string case_filter;
    std::filesystem::path diff_dir;
    std::string json_out;
    stratum::rhi::RhiBackendKind backend = stratum::rhi::RhiBackendKind::Auto;
    stratum::rhi::VkDeviceSelection gpu_selection{};
    bool upscaler_specified = false;
    bool upscaler_enabled = false;
    stratum::render::UpscalerBackend upscaler_backend = stratum::render::UpscalerBackend::Auto;
    stratum::render::UpscalerQuality upscaler_quality = stratum::render::UpscalerQuality::Quality;
    bool upscaler_quality_specified = false;
    float upscaler_sharpness = 0.35f;
    bool upscaler_sharpness_specified = false;
    bool update_golden = false;
    bool sync_validation = false;
    bool best_practices = false;
    bool gpu_assisted = false;
    bool no_auto_plugins = false;
    uint32_t diff_amplify = 4u;
    std::vector<std::string> allowed_vuids;
    std::vector<std::filesystem::path> plugin_paths = global_plugins;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_visual_test_usage(stdout, argv0);
            return 0;
        } else if (arg == "--manifest") {
            const char* v = need_val(arg);
            if (!v) return 2;
            manifest_path = v;
        } else if (arg == "--case") {
            const char* v = need_val(arg);
            if (!v) return 2;
            case_filter = v;
        } else if (arg == "--update-golden") {
            update_golden = true;
        } else if (arg == "--diff-dir") {
            const char* v = need_val(arg);
            if (!v) return 2;
            diff_dir = v;
        } else if (arg == "--backend") {
            const char* v = need_val(arg);
            if (!v || !stratum::rhi::parse_rhi_backend(v, backend)) {
                std::fprintf(stderr, "Invalid --backend value (expected auto|vulkan|opengl|software)\n");
                return 2;
            }
        } else if (arg == "--gpu") {
            const char* v = need_val(arg);
            if (!v) return 2;
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                std::fprintf(stderr, "Invalid --gpu selector '%s': %s\n", v, parsed.error().message.c_str());
                return 2;
            }
            gpu_selection = *parsed;
        } else if (arg == "--upscaler") {
            const char* v = need_val(arg);
            if (!v || !stratum::render::parse_upscaler_cli_option(v, upscaler_enabled, upscaler_backend)) {
                std::fprintf(stderr, "Invalid --upscaler value (expected off|auto|native_tsr|dlss|fsr|xess)\n");
                return 2;
            }
            upscaler_specified = true;
        } else if (arg == "--upscaler-quality") {
            const char* v = need_val(arg);
            if (!v || !stratum::render::parse_upscaler_quality(v, upscaler_quality)) {
                std::fprintf(stderr, "Invalid --upscaler-quality value (expected native_aa|ultra_quality|quality|balanced|performance|ultra_performance)\n");
                return 2;
            }
            upscaler_quality_specified = true;
        } else if (arg == "--upscaler-sharpness") {
            const char* v = need_val(arg);
            if (!v) return 2;
            char* endp = nullptr;
            const double parsed = std::strtod(v, &endp);
            if (endp == v || *endp != '\0' || !std::isfinite(parsed) || parsed < 0.0 || parsed > 1.0) {
                std::fprintf(stderr, "Invalid --upscaler-sharpness value (expected 0.0..1.0)\n");
                return 2;
            }
            upscaler_sharpness = static_cast<float>(parsed);
            upscaler_sharpness_specified = true;
        } else if (arg == "--sync-validation") {
            sync_validation = true;
        } else if (arg == "--best-practices") {
            best_practices = true;
        } else if (arg == "--gpu-assisted") {
            gpu_assisted = true;
        } else if (arg == "--allow-vuid") {
            const char* v = need_val(arg);
            if (!v) return 2;
            allowed_vuids.emplace_back(v);
        } else if (arg == "--amplify") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, diff_amplify) || diff_amplify == 0u || diff_amplify > 32u) {
                std::fprintf(stderr, "Invalid --amplify value (expected 1..32)\n");
                return 2;
            }
        } else if (arg == "--json") {
            const char* v = need_val(arg);
            if (!v) return 2;
            json_out = v;
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            plugin_paths.emplace_back(v);
        } else if (arg == "--no-auto-plugins") {
            no_auto_plugins = true;
        } else if (!arg.starts_with("-") && manifest_path.empty()) {
            manifest_path = arg;
        } else {
            std::fprintf(stderr, "Unknown visual-test option: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_visual_test_usage(stderr, argv0);
            return 2;
        }
    }

    if (manifest_path.empty()) {
        std::fprintf(stderr, "Missing required --manifest <path>\n");
        print_visual_test_usage(stderr, argv0);
        return 2;
    }

    const bool json_to_stdout = (json_out == "-");
    if (json_to_stdout) {
        stratum::set_log_stderr_only(true);
    }

    auto manifest_res = stratum::test::load_golden_manifest(manifest_path);
    if (!manifest_res) {
        std::fprintf(stderr, "Failed loading golden manifest '%s': %s\n",
                     manifest_path.string().c_str(), manifest_res.error().message.c_str());
        return 1;
    }

    const stratum::test::GoldenManifest& manifest = *manifest_res;
    const std::filesystem::path manifest_dir = manifest_path.has_parent_path()
        ? manifest_path.parent_path()
        : std::filesystem::current_path();

    const auto env_flag_set = [](const char* name) noexcept -> bool {
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') return false;
        const std::string_view sv(v);
        return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" || sv == "yes" || sv == "YES";
    };
    const bool env_require_vk_val = env_flag_set("STRATUM_REQUIRE_VK_VALIDATION");
    const bool env_sync_val = env_flag_set("STRATUM_VK_SYNC_VALIDATION");
    if (env_sync_val) {
        sync_validation = true;
    }
    const bool require_vk_val = sync_validation || env_require_vk_val;

    stratum::test::VisualEvalOptions eval_opts{};
    eval_opts.diff_dir = diff_dir;
    eval_opts.update_golden = update_golden;
    eval_opts.always_write_diffs = !diff_dir.empty();
    eval_opts.diff_amplify = diff_amplify;
    eval_opts.plugin_paths = plugin_paths;
    eval_opts.auto_discover_plugins = !no_auto_plugins;

    stratum::test::VisualTestReport report{};
    report.manifest_path = manifest_path.string();
    report.backend = std::string(stratum::rhi::to_string(backend));
    report.sync_validation_requested = sync_validation;
    report.update_golden = update_golden;

#if defined(STRATUM_NO_VULKAN)
    (void)best_practices;
    (void)gpu_assisted;
    (void)allowed_vuids;
    (void)require_vk_val;
    if (!gpu_selection.is_empty()) {
        std::fprintf(stderr, "Vulkan GPU selector '--gpu %s' is unavailable in CPU-only build\n",
                     gpu_selection.describe().c_str());
        return 2;
    }
    if (backend != stratum::rhi::RhiBackendKind::Auto &&
        backend != stratum::rhi::RhiBackendKind::Software) {
        std::fprintf(stderr, "CPU-only visual-test only supports '--backend software' or '--backend auto'\n");
        return 2;
    }
    backend = stratum::rhi::RhiBackendKind::Software;
    (void)upscaler_specified;
    (void)upscaler_enabled;
    (void)upscaler_backend;
    (void)upscaler_quality;
    (void)upscaler_quality_specified;
    (void)upscaler_sharpness;
    (void)upscaler_sharpness_specified;
#endif

    if (backend == stratum::rhi::RhiBackendKind::Software) {
        report = stratum::test::run_golden_manifest_software(
            manifest, manifest_dir, eval_opts, case_filter);
        report.manifest_path = manifest_path.string();
        report.sync_validation_requested = sync_validation;
    } else {
#if !defined(STRATUM_NO_VULKAN)
        const std::string requested_backend_str = (backend == stratum::rhi::RhiBackendKind::Auto)
            ? std::string("auto")
            : std::string(stratum::rhi::to_string(backend));

        for (const stratum::test::GoldenCaseSpec& spec : manifest.cases) {
            if (!case_filter.empty() && spec.name != case_filter) {
                continue;
            }
            if (spec.backend != "all" &&
                requested_backend_str != "auto" &&
                spec.backend != requested_backend_str) {
                continue;
            }

            stratum::scene::SceneDocument doc{};
            std::filesystem::path base_dir = manifest_dir;
            if (auto st = stratum::test::resolve_golden_case_scene(spec, manifest_dir, doc, base_dir); !st) {
                stratum::test::VisualCaseResult cr{};
                cr.name = spec.name;
                cr.backend = requested_backend_str;
                cr.width = spec.width;
                cr.height = spec.height;
                cr.golden_path = stratum::test::resolve_golden_image_path(
                    spec, manifest_dir, requested_backend_str).string();
                cr.passed = false;
                cr.failure_reasons.push_back("Scene load failed: " + st.error().message);
                report.cases.push_back(std::move(cr));
                continue;
            }

            std::vector<std::filesystem::path> case_plugins = plugin_paths;
            if (case_plugins.empty() && !no_auto_plugins && spec.scene_type == "file" && !base_dir.empty()) {
                case_plugins = discover_soak_project_plugins(base_dir / "scene.stscene");
            }

            stratum::test::PpmImage frame1{};
            stratum::test::PpmImage frame2{};
            bool have_frame1 = false;
            bool have_frame2 = false;
            bool is_software_vk = false;
            std::string active_backend_str = requested_backend_str;
            stratum::rhi::ValidationReport vrep{};
            std::string run_err;

            const uint32_t sim_steps = (spec.sim_ticks > 0u)
                ? spec.sim_ticks
                : ((spec.frames > 1u) ? spec.frames : 0u);
            const bool is_vk_request =
                (backend == stratum::rhi::RhiBackendKind::Vulkan || backend == stratum::rhi::RhiBackendKind::Auto);
            const auto parsed_dbg = stratum::rhi::parse_debug_view_mode(spec.debug_view_mode);

            auto run_single_pass = [&](stratum::test::PpmImage& out_img,
                                       stratum::test::PpmImage* out_static_repeat,
                                       bool record_meta) -> bool {
                stratum::runtime::EngineRuntime rt;
                stratum::runtime::RuntimeConfig rcfg{};
                rcfg.backend = backend;
                rcfg.device_selection = gpu_selection;
                rcfg.headless = true;
                rcfg.enable_renderer = true;
                rcfg.width = spec.width;
                rcfg.height = spec.height;
                rcfg.enable_validation = is_vk_request;
                rcfg.require_validation = is_vk_request && require_vk_val;
                rcfg.enable_sync_validation = is_vk_request && sync_validation;
                rcfg.enable_best_practices = is_vk_request && best_practices;
                rcfg.enable_gpu_assisted = is_vk_request && gpu_assisted;
                rcfg.allowed_validation_vuids = allowed_vuids;
                rcfg.nextgen = spec.enable_nextgen ||
                               (upscaler_specified && upscaler_enabled) ||
                               (!upscaler_specified && (upscaler_quality_specified || upscaler_sharpness_specified));
                if (upscaler_specified) {
                    rcfg.enable_upscaling = upscaler_enabled;
                    rcfg.upscaler_backend = upscaler_backend;
                } else if (upscaler_quality_specified || upscaler_sharpness_specified) {
                    rcfg.enable_upscaling = true;
                    rcfg.upscaler_backend = stratum::render::UpscalerBackend::Auto;
                }
                if (upscaler_quality_specified) {
                    rcfg.upscaler_quality = upscaler_quality;
                }
                if (upscaler_sharpness_specified) {
                    rcfg.upscaler_sharpness = upscaler_sharpness;
                }
                rcfg.enable_ddgi = spec.enable_ddgi;
                rcfg.enable_atmosphere = spec.enable_atmosphere;
                rcfg.enable_volumetric_clouds = spec.enable_volumetric_clouds;
                rcfg.enable_pbr_maps = spec.enable_nextgen;
                rcfg.enable_cloth_hair = spec.enable_cloth_hair;
                rcfg.shadow_map_size = 1024u;
                rcfg.enable_audio = false;
                rcfg.enable_animation = true;
                rcfg.enable_ai = false;
                rcfg.enable_scripts = false;
                rcfg.enable_particles = true;
                rcfg.enable_ui = spec.enable_ui_overlay;
                rcfg.start_paused = (sim_steps == 0u);
                rcfg.rng_seed = spec.seed;
                rcfg.plugin_paths = case_plugins;

                bool ok = false;
                if (auto st = rt.init(rcfg); !st) {
                    run_err = "EngineRuntime init failed: " + st.error().message;
                } else {
                    if (record_meta) {
                        active_backend_str = std::string(rt.renderer().active_backend_name());
                        if (rt.renderer().active_backend() == stratum::rhi::RhiBackendKind::Vulkan &&
                            rt.renderer().context().is_initialized()) {
                            is_software_vk =
                                (rt.renderer().context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
                        }
                    }

                    // Configure Next-Gen TAA / Bloom determinism overrides cleanly before staging
                    if (rt.renderer().active_backend() == stratum::rhi::RhiBackendKind::Vulkan) {
                        stratum::render::RendererConfig rmod = rt.renderer().config();
                        bool rchanged = false;
                        if (spec.enable_nextgen && rmod.enable_taa != spec.enable_taa) {
                            rmod.enable_taa = spec.enable_taa;
                            rchanged = true;
                        }
                        if (spec.enable_bloom && !rmod.enable_bloom) {
                            rmod.enable_bloom = true;
                            rchanged = true;
                        }
                        if (rchanged) {
                            if (auto cst = rt.renderer().set_config(rmod); !cst) {
                                run_err = "Renderer set_config failed: " + cst.error().message;
                            }
                        }
                    }
                    if (run_err.empty() && parsed_dbg.has_value()) {
                        rt.renderer().set_debug_view_mode(*parsed_dbg);
                    }

                    if (run_err.empty()) {
                        if (auto lst = rt.load_scene_document(doc, base_dir); !lst) {
                            run_err = "Scene staging failed: " + lst.error().message;
                        }
                    }

                    if (run_err.empty() && spec.enable_ui_overlay) {
                        if (auto ust = stratum::test::populate_golden_ui_overlay(
                                rt.ui(), spec.width, spec.height); !ust) {
                            run_err = "UI overlay build failed: " + ust.error().message;
                        }
                    }

                    const auto capture_frame = [&](stratum::test::PpmImage& dst_img, float step_dt) -> bool {
                        if (auto sres = rt.step_frame(step_dt); !sres) {
                            run_err = "step_frame failed: " + sres.error().message;
                            return false;
                        }
                        stratum::render::FrameStats fstats{};
                        (void)rt.flush_and_readback_stats(fstats);
                        std::vector<uint8_t> rgba8;
                        uint32_t rw = 0u, rh = 0u;
                        if (auto rst = rt.renderer().readback_ldr_rgba8(rgba8, rw, rh); !rst) {
                            run_err = "readback_ldr_rgba8 failed: " + rst.error().message;
                            return false;
                        }
                        auto ppm_res = stratum::test::ppm_from_rgba8(rgba8, rw, rh);
                        if (!ppm_res) {
                            run_err = "ppm_from_rgba8 failed: " + ppm_res.error().message;
                            return false;
                        }
                        dst_img = std::move(*ppm_res);
                        // Both Vulkan (UiRenderer) and OpenGL (native GPU UI pass) render UI on GPU.
                        // Only pure-CPU Software backend uses CPU UI compositing.
                        if (spec.enable_ui_overlay &&
                            rt.renderer().active_backend() == stratum::rhi::RhiBackendKind::Software) {
                            if (auto cst = stratum::test::composite_ui_draw_list_cpu(
                                    dst_img, rt.ui().draw_list(), rt.ui().font(), &rt.assets()); !cst) {
                                run_err = "CPU UI composite failed: " + cst.error().message;
                                return false;
                            }
                        }
                        return true;
                    };

                    if (run_err.empty()) {
                        if (sim_steps > 0u) {
                            const float fixed_dt = rt.clock().fixed_dt_f32();
                            for (uint32_t tick = 0u; tick + 1u < sim_steps && run_err.empty(); ++tick) {
                                if (auto sres = rt.step_frame(fixed_dt); !sres) {
                                    run_err = "fixed-dt step_frame failed: " + sres.error().message;
                                    break;
                                }
                            }
                            if (run_err.empty() && capture_frame(out_img, fixed_dt)) {
                                ok = true;
                            }
                        } else {
                            if (capture_frame(out_img, 0.0f)) {
                                ok = true;
                                if (out_static_repeat != nullptr) {
                                    (void)capture_frame(*out_static_repeat, 0.0f);
                                }
                            }
                        }
                    }
                }

                rt.shutdown();
                const auto pass_vrep = rt.renderer().context().validation_report();
                if (record_meta) {
                    vrep = pass_vrep;
                } else {
                    vrep.validation_enabled = vrep.validation_enabled && pass_vrep.validation_enabled;
                    vrep.sync_validation_enabled = vrep.sync_validation_enabled && pass_vrep.sync_validation_enabled;
                    vrep.error_count += pass_vrep.error_count;
                    vrep.sync_error_count += pass_vrep.sync_error_count;
                    vrep.warning_count += pass_vrep.warning_count;
                }
                return ok;
            };

            if (sim_steps > 0u) {
                if (run_single_pass(frame1, nullptr, true)) {
                    have_frame1 = true;
                    if (run_single_pass(frame2, nullptr, false)) {
                        have_frame2 = true;
                    }
                }
            } else {
                if (run_single_pass(frame1, &frame2, true)) {
                    have_frame1 = true;
                    have_frame2 = (frame2.width > 0u && frame2.height > 0u);
                }
            }

            if (report.backend == "auto" && !active_backend_str.empty()) {
                report.backend = active_backend_str;
            }

            if (!run_err.empty() || !have_frame1) {
                stratum::test::VisualCaseResult cr{};
                cr.name = spec.name;
                cr.backend = active_backend_str;
                cr.width = spec.width;
                cr.height = spec.height;
                cr.golden_path = stratum::test::resolve_golden_image_path(
                    spec, manifest_dir, active_backend_str).string();
                cr.vk_validation_errors = vrep.error_count;
                cr.vk_sync_errors = vrep.sync_error_count;
                cr.vk_validation_warnings = vrep.warning_count;
                cr.vk_validation_enabled = vrep.validation_enabled;
                cr.vk_sync_validation_enabled = vrep.sync_validation_enabled;
                cr.passed = false;
                cr.failure_reasons.push_back(run_err.empty() ? "No rendered frame captured" : run_err);
                report.cases.push_back(std::move(cr));
            } else {
                stratum::test::VisualEvalOptions case_opts = eval_opts;
                case_opts.use_gpu_thresholds = (active_backend_str != "software");
                case_opts.require_validation = (active_backend_str == "vulkan") && require_vk_val;
                case_opts.require_sync_validation = (active_backend_str == "vulkan") && sync_validation;
                case_opts.is_software_vulkan = is_software_vk;
                stratum::test::VisualCaseResult cr = stratum::test::evaluate_visual_case(
                    spec,
                    manifest_dir,
                    active_backend_str,
                    frame1,
                    case_opts,
                    vrep.error_count,
                    vrep.sync_error_count,
                    vrep.warning_count,
                    vrep.validation_enabled,
                    vrep.sync_validation_enabled,
                    have_frame2 ? &frame2 : nullptr);
                report.cases.push_back(std::move(cr));
            }
        }

        report.total_cases = static_cast<uint32_t>(report.cases.size());
        for (const auto& cr : report.cases) {
            if (cr.passed) {
                ++report.passed_cases;
            } else {
                ++report.failed_cases;
            }
            report.total_vk_validation_errors += cr.vk_validation_errors;
            report.total_vk_sync_errors += cr.vk_sync_errors;
        }
        report.leaked_bytes_after_teardown = stratum::MemoryTracker::total_live_bytes();
        report.passed =
            (report.total_cases > 0u) &&
            (report.failed_cases == 0u) &&
            (report.total_vk_validation_errors == 0ULL) &&
            (report.total_vk_sync_errors == 0ULL) &&
            (report.leaked_bytes_after_teardown == 0ULL);
#endif
    }

    if (json_to_stdout) {
        const std::string payload = stratum::test::format_visual_report_json(report, 2);
        std::fwrite(payload.data(), 1u, payload.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    } else {
        if (!json_out.empty()) {
            if (auto wst = stratum::test::write_visual_report_json(json_out, report); !wst) {
                std::fprintf(stderr, "Failed writing visual report JSON: %s\n", wst.error().message.c_str());
                return 1;
            }
        }
        for (const auto& cr : report.cases) {
            const double psnr_print = std::isfinite(cr.metrics.psnr_db) ? cr.metrics.psnr_db : 999.0;
            std::printf(
                "  [%s] %-32s | backend=%-8s | psnr=%6.2fdB | ssim=%.5f | rmse=%5.2f | max_d=%3u | vk_err=%llu | sync_err=%llu\n",
                cr.passed ? "PASS" : "FAIL",
                cr.name.c_str(),
                cr.backend.c_str(),
                psnr_print,
                cr.metrics.ssim,
                cr.metrics.rmse,
                static_cast<unsigned>(cr.metrics.max_channel_delta),
                static_cast<unsigned long long>(cr.vk_validation_errors),
                static_cast<unsigned long long>(cr.vk_sync_errors));
            if (!cr.passed) {
                for (const std::string& reason : cr.failure_reasons) {
                    std::fprintf(stderr, "    [FAIL] %s: %s\n", cr.name.c_str(), reason.c_str());
                }
                if (!cr.diff_path.empty()) {
                    std::fprintf(stderr, "    [DIFF] %s\n", cr.diff_path.c_str());
                }
            }
        }
        std::printf(
            "StratumVisualTest | manifest=%s | backend=%s | cases=%u/%u | vk_err=%llu | sync_err=%llu | leaked=%llu | status=%s\n",
            report.manifest_path.c_str(),
            report.backend.c_str(),
            report.passed_cases,
            report.total_cases,
            static_cast<unsigned long long>(report.total_vk_validation_errors),
            static_cast<unsigned long long>(report.total_vk_sync_errors),
            static_cast<unsigned long long>(report.leaked_bytes_after_teardown),
            report.passed ? "PASS" : "FAIL");
    }

    if (report.total_cases == 0u) {
        std::fprintf(stderr, "StratumVisualTest FAILED: no manifest cases matched filter\n");
        return 1;
    }
    if (report.leaked_bytes_after_teardown != 0ULL) {
        std::fprintf(stderr, "StratumVisualTest FAILED: memory leak detected (%llu live bytes)\n",
                     static_cast<unsigned long long>(report.leaked_bytes_after_teardown));
        return 1;
    }
    return report.passed ? 0 : 1;
}

void print_validate_render_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s validate-render [options]\n"
        "  --all-gpus                 Validate all eligible Vulkan GPUs and compute cross-GPU PSNR/SSIM parity\n"
        "  --gpu <index|name>         Select a specific Vulkan GPU (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --backend <kind>           Target backend(s): all|vulkan|opengl|software (default: all on GPU, software on CPU-only)\n"
        "  --sync-validation          Require Khronos VVL + Vulkan Synchronization Validation (0 errors/0 hazards)\n"
        "  --best-practices           Enable Vulkan Best-Practices validation on main passes\n"
        "  --gpu-assisted             Enable Vulkan GPU-Assisted validation on main passes\n"
        "  --no-optional-probes       Skip isolated Best-Practices / GPU-Assisted probe reporting\n"
        "  --strict                   Strict production gate (fail on any VVL error, sync hazard, pixel defect, parity failure, or leak)\n"
        "  --width <N>                Render width in pixels (64..1920, default 320)\n"
        "  --height <N>               Render height in pixels (64..1080, default 180)\n"
        "  --feature <id>             Run a specific feature ID (repeatable; default runs all 9 cases)\n"
        "  --json                     Emit structured JSON report to stdout\n"
        "  --output-report <path>     Write structured JSON report to file\n"
        "  --save-captures <dir>      Save per-device PNG captures & cross-GPU diff heatmaps\n"
        "  --project-root <dir>       Override project/repo root for demo scene discovery\n"
        "  --plugin <path>            Load additional Stratum plugin shared library (repeatable)\n"
        "  --allow-vuid <vuid>        Explicitly allowlist a VUID during validation (repeatable)\n"
        "  -h, --help                 Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

int cmd_validate_render(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = (argc > 0 && argv[0]) ? std::string_view(argv[0]) : std::string_view("stratum");
    stratum::render::HardwareRenderValidationConfig cfg{};
#if defined(STRATUM_NO_VULKAN)
    cfg.backend = "software";
#else
    cfg.backend = "all";
#endif
    cfg.plugin_paths = global_plugins;

    bool json_stdout = false;
    for (int j = 2; j < argc; ++j) {
        if (std::string_view(argv[j]) == "--json") {
            json_stdout = true;
            break;
        }
    }
    if (json_stdout) {
        stratum::set_log_stderr_only(true);
    }

    auto emit_cli_parse_error = [&](const std::string& msg) -> int {
        if (json_stdout) {
            stratum::scene::JsonValue err_j = stratum::scene::JsonValue::make_object();
            err_j.set("passed", false);
            err_j.set("error_code", std::string(stratum::to_string(stratum::ErrorCode::InvalidArgument)));
            err_j.set("error", msg);
            const std::string txt = stratum::scene::dump_json(err_j, 2);
            std::fprintf(stdout, "%s\n", txt.c_str());
        } else {
            std::fprintf(stderr, "%s\n", msg.c_str());
        }
        return 2;
    };

    std::filesystem::path output_report_path;

    auto need_val = [&](int& idx, std::string_view flag, std::string& err_msg) -> const char* {
        if (idx + 1 >= argc) {
            err_msg = "Missing value for " + std::string(flag);
            return nullptr;
        }
        return argv[++idx];
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        std::string parse_err;
        if (arg == "--help" || arg == "-h") {
            print_validate_render_usage(stdout, argv0);
            return 0;
        } else if (arg == "--all-gpus") {
            cfg.all_gpus = true;
        } else if (arg == "--gpu") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                return emit_cli_parse_error(
                    "Invalid --gpu selector '" + std::string(v) + "': " + parsed.error().message);
            }
            cfg.gpu_selection = *parsed;
        } else if (arg == "--backend") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            cfg.backend = v;
            if (cfg.backend != "all" && cfg.backend != "vulkan" &&
                cfg.backend != "opengl" && cfg.backend != "software") {
                return emit_cli_parse_error(
                    "Invalid --backend '" + std::string(v) + "' (expected all|vulkan|opengl|software)");
            }
        } else if (arg == "--sync-validation") {
            cfg.sync_validation = true;
            cfg.require_validation = true;
        } else if (arg == "--best-practices") {
            cfg.enable_best_practices = true;
        } else if (arg == "--gpu-assisted") {
            cfg.enable_gpu_assisted = true;
        } else if (arg == "--no-optional-probes") {
            cfg.probe_optional_validation = false;
        } else if (arg == "--strict") {
            cfg.strict = true;
        } else if (arg == "--json") {
            json_stdout = true;
        } else if (arg == "--output-report") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            output_report_path = v;
        } else if (arg == "--save-captures") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            cfg.save_captures_dir = v;
        } else if (arg == "--project-root") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            cfg.project_root = v;
        } else if (arg == "--width") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            if (!parse_u32(v, cfg.width) || cfg.width < 64u || cfg.width > 1920u) {
                return emit_cli_parse_error("Invalid --width '" + std::string(v) + "' (expected 64..1920)");
            }
        } else if (arg == "--height") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            if (!parse_u32(v, cfg.height) || cfg.height < 64u || cfg.height > 1080u) {
                return emit_cli_parse_error("Invalid --height '" + std::string(v) + "' (expected 64..1080)");
            }
        } else if (arg == "--feature") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            cfg.feature_filter.emplace_back(v);
        } else if (arg == "--plugin") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            cfg.plugin_paths.emplace_back(v);
        } else if (arg == "--allow-vuid") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_parse_error(parse_err);
            cfg.allowed_vuids.emplace_back(v);
        } else {
            if (!json_stdout) {
                print_validate_render_usage(stderr, argv0);
            }
            return emit_cli_parse_error("Unknown validate-render option: " + std::string(arg));
        }
    }

    auto rep_res = stratum::render::run_hardware_render_validation(cfg);
    if (!rep_res) {
        if (json_stdout) {
            stratum::scene::JsonValue err_j = stratum::scene::JsonValue::make_object();
            err_j.set("passed", false);
            err_j.set("error_code", std::string(stratum::to_string(rep_res.error().code)));
            err_j.set("error", rep_res.error().message);
            const std::string txt = stratum::scene::dump_json(err_j, 2);
            std::fprintf(stdout, "%s\n", txt.c_str());
        } else {
            std::fprintf(stderr, "validate-render failed: %s\n", rep_res.error().message.c_str());
        }
        return 1;
    }

    stratum::render::HardwareRenderValidationReport report = std::move(*rep_res);
    const uint64_t final_live = stratum::MemoryTracker::total_live_bytes();
    if (final_live > 0ULL) {
        report.leaked_bytes_after_teardown = std::max(report.leaked_bytes_after_teardown, final_live);
        report.passed = false;
        report.failure_reasons.push_back(
            "Process-level MemoryTracker leak detected: " + std::to_string(final_live) + " live bytes");
    }

    if (!output_report_path.empty()) {
        if (auto wst = stratum::render::write_hardware_validation_report_json(output_report_path, report); !wst) {
            if (json_stdout) {
                stratum::scene::JsonValue err_j = stratum::scene::JsonValue::make_object();
                err_j.set("passed", false);
                err_j.set("error_code", std::string(stratum::to_string(wst.error().code)));
                err_j.set("error", "Failed writing validation report '" + output_report_path.string() + "': " + wst.error().message);
                const std::string txt = stratum::scene::dump_json(err_j, 2);
                std::fprintf(stdout, "%s\n", txt.c_str());
            } else {
                std::fprintf(stderr, "Failed writing validation report '%s': %s\n",
                             output_report_path.string().c_str(), wst.error().message.c_str());
            }
            return 1;
        }
    }

    if (json_stdout) {
        const std::string txt = stratum::render::to_json(report, 2);
        std::fprintf(stdout, "%s\n", txt.c_str());
    } else {
        std::fprintf(stdout,
                     "Stratum Hardware Render Validation: %s (devices=%u/%u, features=%u/%u, "
                     "vvl_errors=%llu, sync_errors=%llu, live_bytes=%llu)\n",
                     report.passed ? "PASS" : "FAIL",
                     report.passed_devices, report.total_devices,
                     report.passed_feature_runs, report.total_feature_runs,
                     static_cast<unsigned long long>(report.total_vk_validation_errors),
                     static_cast<unsigned long long>(report.total_vk_sync_errors),
                     static_cast<unsigned long long>(report.leaked_bytes_after_teardown));
        for (const auto& d : report.devices) {
            std::fprintf(stdout,
                         "  [%s] %s | %s | features=%u/%u | vvl_err=%llu | sync_err=%llu | leaked=%lluB\n",
                         d.passed ? "PASS" : "FAIL",
                         d.device_id.c_str(),
                         d.device_name.c_str(),
                         d.passed_features,
                         static_cast<uint32_t>(d.features.size()),
                         static_cast<unsigned long long>(d.total_vk_validation_errors),
                         static_cast<unsigned long long>(d.total_vk_sync_errors),
                         static_cast<unsigned long long>(d.leaked_bytes_after_teardown));
            if (d.backend == "vulkan") {
                std::fprintf(stdout,
                             "         probes: best_practices=%s (%s) | gpu_assisted=%s (%s)\n",
                             d.validation_probe.best_practices_active ? "active" : "inactive",
                             d.validation_probe.best_practices_detail.c_str(),
                             d.validation_probe.gpu_assisted_active ? "active" : "inactive",
                             d.validation_probe.gpu_assisted_detail.c_str());
            }
            for (const auto& f : d.features) {
                if (!f.passed) {
                    std::fprintf(stderr, "    [FAIL %s] %s\n",
                                 f.feature_id.c_str(),
                                 f.failure_reasons.empty() ? "unknown" : f.failure_reasons.front().c_str());
                }
            }
        }
        for (const auto& p : report.cross_gpu_parity) {
            std::fprintf(stdout,
                         "  [PARITY %s] %s vs %s | avg_psnr=%.2f dB (min=%.2f dB) | avg_ssim=%.4f (min=%.4f) | %u/%u\n",
                         p.passed ? "PASS" : "FAIL",
                         p.device_a_id.c_str(),
                         p.device_b_id.c_str(),
                         p.avg_psnr_db, p.min_psnr_db,
                         p.avg_ssim, p.min_ssim,
                         p.passed_features,
                         static_cast<uint32_t>(p.features.size()));
            for (const auto& pf : p.features) {
                std::fprintf(stdout,
                             "    [%s] %-28s PSNR=%6.2f dB (min %5.2f) SSIM=%.4f (min %.4f) MAE=%5.2f max=%u%s\n",
                             pf.passed ? "OK" : "FAIL",
                             pf.feature_id.c_str(),
                             pf.metrics.psnr_db, pf.min_psnr_db,
                             pf.metrics.ssim, pf.min_ssim,
                             pf.metrics.mae,
                             static_cast<unsigned>(pf.metrics.max_channel_diff),
                             pf.is_capability_divergent ? " [divergent-hw]" : "");
            }
        }
    }

    const bool clean_pass = report.passed &&
                            report.total_vk_validation_errors == 0ULL &&
                            report.total_vk_sync_errors == 0ULL &&
                            report.leaked_bytes_after_teardown == 0ULL;
    return clean_pass ? 0 : 1;
}

void print_prewarm_cache_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s prewarm-cache [options]\n"
        "  --scene <path>        Scene (.stscene) file to scan and prewarm (repeatable)\n"
        "  --dir <path>          Directory to recursively scan for .stscene and .stmat files (repeatable)\n"
        "  --cache-dir <dir>     Persistent versioned cache directory (default: Stratum cache dir)\n"
        "  --gpu <sel>           Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --plugin <path>       Load Stratum plugin shared library for custom material nodes (repeatable)\n"
        "  --verify-warm         Run a second cold-memory boot against --cache-dir and verify warm cache hit rate\n"
        "  --sync-validation     Require Khronos VVL + Vulkan Synchronization Validation (0 errors/hazards)\n"
        "  --strict              Fail non-zero on any material error, warm miss, VVL error, or memory leak\n"
        "  --json                Emit clean structured JSON report to stdout (logs routed to stderr)\n"
        "  -h, --help            Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

int cmd_prewarm_cache(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = (argc > 0 && argv[0]) ? std::string_view(argv[0]) : std::string_view("stratum");

    bool json_stdout = false;
    for (int j = 2; j < argc; ++j) {
        if (std::string_view(argv[j]) == "--json") {
            json_stdout = true;
            break;
        }
    }
    struct LogStderrGuard {
        bool active = false;
        explicit LogStderrGuard(bool on) : active(on) {
            if (active) stratum::set_log_stderr_only(true);
        }
        ~LogStderrGuard() noexcept {
            if (active) stratum::set_log_stderr_only(false);
        }
    } log_guard{json_stdout};

    auto emit_cli_error = [&](stratum::ErrorCode code, const std::string& msg, int rc) -> int {
        if (json_stdout) {
            stratum::scene::JsonValue ej = stratum::scene::JsonValue::make_object();
            ej.set("passed", false);
            ej.set("error_code", std::string(stratum::to_string(code)));
            ej.set("error", msg);
            const std::string txt = stratum::scene::dump_json(ej, 2);
            std::fprintf(stdout, "%s\n", txt.c_str());
        } else {
            std::fprintf(stderr, "prewarm-cache error (%s): %s\n",
                         std::string(stratum::to_string(code)).c_str(), msg.c_str());
        }
        return rc;
    };

    std::vector<std::filesystem::path> scene_paths;
    std::vector<std::filesystem::path> scan_dirs;
    std::filesystem::path cache_dir;
    stratum::rhi::VkDeviceSelection gpu_selection{};
    bool gpu_requested = false;
    std::vector<std::filesystem::path> plugins = global_plugins;
    bool verify_warm = false;
    bool sync_validation = false;
    bool strict = false;

    auto need_val = [&](int& idx, std::string_view flag, std::string& err_msg) -> const char* {
        if (idx + 1 >= argc) {
            err_msg = "Missing value for " + std::string(flag);
            return nullptr;
        }
        return argv[++idx];
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        std::string parse_err;
        if (arg == "--help" || arg == "-h") {
            print_prewarm_cache_usage(stdout, argv0);
            return 0;
        } else if (arg == "--scene") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_error(stratum::ErrorCode::InvalidArgument, parse_err, 2);
            scene_paths.emplace_back(v);
        } else if (arg == "--dir") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_error(stratum::ErrorCode::InvalidArgument, parse_err, 2);
            scan_dirs.emplace_back(v);
        } else if (arg == "--cache-dir") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_error(stratum::ErrorCode::InvalidArgument, parse_err, 2);
            cache_dir = v;
        } else if (arg == "--gpu") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_error(stratum::ErrorCode::InvalidArgument, parse_err, 2);
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                return emit_cli_error(
                    stratum::ErrorCode::InvalidArgument,
                    "Invalid --gpu selector '" + std::string(v) + "': " + parsed.error().message, 2);
            }
            gpu_selection = *parsed;
            gpu_requested = true;
        } else if (arg == "--plugin") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_cli_error(stratum::ErrorCode::InvalidArgument, parse_err, 2);
            plugins.emplace_back(v);
        } else if (arg == "--verify-warm") {
            verify_warm = true;
        } else if (arg == "--sync-validation") {
            sync_validation = true;
        } else if (arg == "--strict") {
            strict = true;
        } else if (arg == "--json") {
            json_stdout = true;
        } else {
            return emit_cli_error(
                stratum::ErrorCode::InvalidArgument,
                "Unknown prewarm-cache option: " + std::string(arg), 2);
        }
    }

    if (scene_paths.empty() && scan_dirs.empty()) {
        return emit_cli_error(
            stratum::ErrorCode::InvalidArgument,
            "prewarm-cache requires at least one --scene <path> or --dir <path>", 2);
    }

#if defined(STRATUM_NO_VULKAN)
    if (gpu_requested) {
        return emit_cli_error(
            stratum::ErrorCode::Unsupported,
            "GPU selection (--gpu) is unavailable in CPU-only builds (STRATUM_NO_VULKAN=ON)", 2);
    }
    if (sync_validation) {
        return emit_cli_error(
            stratum::ErrorCode::Unsupported,
            "Vulkan synchronization validation (--sync-validation) is unavailable in CPU-only builds (STRATUM_NO_VULKAN=ON)", 2);
    }
#else
    (void)gpu_requested;
#endif

    if (cache_dir.empty()) {
        cache_dir = stratum::rhi::resolve_default_cache_dir();
    }
    if (cache_dir.empty()) {
        return emit_cli_error(
            stratum::ErrorCode::InvalidArgument,
            "Cache directory is disabled (set --cache-dir <dir> to override STRATUM_CACHE_DIR)", 2);
    }

    std::vector<std::string> errors;
    std::vector<std::filesystem::path> discovered_scenes;
    std::vector<std::filesystem::path> discovered_materials;
    std::unordered_set<std::string> seen_scene_keys;
    std::unordered_set<std::string> seen_mat_keys;

    auto add_scene_path = [&](const std::filesystem::path& p) {
        std::error_code ec;
        const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
        const std::string key = ec ? p.generic_string() : canon.generic_string();
        if (seen_scene_keys.insert(key).second) {
            discovered_scenes.push_back(ec ? p : canon);
        }
    };
    auto add_mat_path = [&](const std::filesystem::path& p) {
        std::error_code ec;
        const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
        const std::string key = ec ? p.generic_string() : canon.generic_string();
        if (seen_mat_keys.insert(key).second) {
            discovered_materials.push_back(ec ? p : canon);
        }
    };

    for (const std::filesystem::path& sp : scene_paths) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(sp, ec) || ec) {
            return emit_cli_error(
                stratum::ErrorCode::NotFound,
                "Scene file not found: " + sp.string(), 1);
        }
        add_scene_path(sp);
    }

    for (const std::filesystem::path& dir : scan_dirs) {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec) || ec) {
            return emit_cli_error(
                stratum::ErrorCode::NotFound,
                "Directory not found: " + dir.string(), 1);
        }
        for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) continue;
            const std::string ext = entry.path().extension().string();
            if (ext == ".stscene") {
                add_scene_path(entry.path());
            } else if (ext == ".stmat") {
                add_mat_path(entry.path());
            }
        }
    }

    // Expand prefabs in all discovered .stscene files to uncover all referenced .stmat materials.
    for (const std::filesystem::path& sp : discovered_scenes) {
        auto doc_res = stratum::scene::load_stscene(sp);
        if (!doc_res) {
            errors.push_back("Failed loading scene '" + sp.string() + "': " + doc_res.error().message);
            continue;
        }
        stratum::scene::SceneDocument work_doc = std::move(*doc_res);
        if (!work_doc.prefab_instances.empty()) {
            if (auto exp_res = stratum::scene::resolve_scene_prefabs(work_doc, sp.parent_path(), nullptr)) {
                work_doc = std::move(exp_res->expanded_doc);
            } else {
                errors.push_back("Failed expanding prefabs in '" + sp.string() + "': " + exp_res.error().message);
            }
        }
        for (const stratum::scene::SceneEntity& se : work_doc.entities) {
            if (se.material_graph_uri.empty()) continue;
            std::string_view raw = se.material_graph_uri;
            if (raw.starts_with("file://")) raw.remove_prefix(7u);
            std::filesystem::path mp(raw);
            if (mp.is_relative()) {
                mp = sp.parent_path() / mp;
            }
            add_mat_path(mp);
        }
    }

    std::sort(discovered_scenes.begin(), discovered_scenes.end());
    std::sort(discovered_materials.begin(), discovered_materials.end());

    struct PrewarmPassMetrics {
        bool ok = false;
        bool pipeline_cache_warm = false;
        uint64_t pipeline_cache_bytes = 0ULL;
        uint32_t materials_prewarmed = 0u;
        uint32_t materials_failed = 0u;
        uint64_t glslc_invocations = 0ULL;
        uint64_t vk_validation_errors = 0ULL;
        uint64_t vk_sync_errors = 0ULL;
        double elapsed_ms = 0.0;
        stratum::rhi::PipelineHitchStats hitch{};
    };

    PrewarmPassMetrics pass1{};
    PrewarmPassMetrics pass2{};
    std::string mode = "cpu_only";
    std::string gpu_device_name = "CPU Software Prewarm";
    uint32_t gpu_vendor_id = 0u;
    uint32_t gpu_device_id = 0u;

    {
        stratum::plugin::PluginManager pm;
        for (const std::filesystem::path& pp : plugins) {
            if (auto pres = pm.load_plugin(pp); !pres) {
                pm.unload_all();
                return emit_cli_error(
                    pres.error().code,
                    "Failed loading plugin '" + pp.string() + "': " + pres.error().message, 1);
            }
        }

        auto run_pass = [&](PrewarmPassMetrics& out_m) -> bool {
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t glslc_before = stratum::scene::material_glslc_invocation_count();

#if !defined(STRATUM_NO_VULKAN)
            mode = "vulkan";
            stratum::render::Renderer ren;
            stratum::render::RendererConfig rcfg{};
            rcfg.enable_nextgen_defaults();
            rcfg.backend = stratum::rhi::RhiBackendKind::Vulkan;
            rcfg.headless = true;
            rcfg.width = 256u;
            rcfg.height = 256u;
            rcfg.device_selection = gpu_selection;
            rcfg.enable_pipeline_cache = true;
            rcfg.pipeline_cache_dir = cache_dir;
            rcfg.enable_async_pipeline_prewarm = true;
            rcfg.prewarm_worker_threads = 1u;
            rcfg.enable_validation = sync_validation;
            rcfg.require_validation = sync_validation;
            rcfg.enable_sync_validation = sync_validation;

            if (auto ist = ren.init(rcfg); !ist) {
                errors.push_back("Renderer init failed: " + ist.error().message);
                out_m.ok = false;
                return false;
            }
            if (ren.context().is_initialized()) {
                const auto& dprops = ren.context().device_properties();
                gpu_device_name = dprops.deviceName;
                gpu_vendor_id = dprops.vendorID;
                gpu_device_id = dprops.deviceID;
            }

            const bool bindless = ren.bindless_textures_active();
            for (const std::filesystem::path& mp : discovered_materials) {
                auto gres = stratum::scene::load_stmat(mp);
                if (!gres) {
                    ++out_m.materials_failed;
                    errors.push_back("Failed loading .stmat '" + mp.string() + "': " + gres.error().message);
                    continue;
                }
                stratum::scene::MaterialCompileOptions copts{};
                copts.bindless_textures = bindless;
                copts.nextgen_outputs = true;
                auto cres = stratum::scene::compile_material_graph(*gres, copts);
                if (!cres) {
                    ++out_m.materials_failed;
                    errors.push_back("Failed compiling .stmat '" + mp.string() + "': " + cres.error().message);
                    continue;
                }

                std::vector<stratum::render::CustomMaterialParamSlot> rslots;
                rslots.reserve(cres->parameter_slots.size());
                for (const stratum::scene::MaterialParameterSlot& ps : cres->parameter_slots) {
                    rslots.push_back(stratum::render::CustomMaterialParamSlot{
                        ps.name, ps.slot_index, static_cast<uint8_t>(ps.type), ps.default_value
                    });
                }

                stratum::render::CustomMaterialSourceDesc src{};
                src.material_id = cres->graph_hash;
                src.material_graph_hash = cres->graph_hash;
                src.content_hash = stratum::fnv1a_64(cres->glsl_fragment_source);
                src.alpha_blend = cres->alpha_blend;
                src.debug_name = mp.filename().string();
                src.parameter_slots = std::move(rslots);
                std::string glsl_copy = std::move(cres->glsl_fragment_source);
                const std::string dbg_copy = src.debug_name;
                const std::filesystem::path shader_dir_copy = cache_dir / "shaders";
                src.spv_compiler_fn = [glsl_captured = std::move(glsl_copy), dbg_copy, shader_dir_copy](
                                          const std::atomic<bool>& cancelled) -> stratum::Result<std::vector<uint32_t>> {
                    if (cancelled.load(std::memory_order_acquire)) {
                        return std::unexpected(stratum::make_error(stratum::ErrorCode::Internal, "Cancelled"));
                    }
                    stratum::rhi::ShaderCacheConfig scfg{};
                    scfg.cache_dir = shader_dir_copy;
                    scfg.enable_disk_persistence = true;
                    stratum::rhi::ShaderCache local_sc(std::move(scfg));
                    return stratum::scene::compile_material_glsl_to_spv(glsl_captured, dbg_copy, &local_sc);
                };

                auto sres = ren.submit_custom_material_async(std::move(src), stratum::rhi::PrewarmPriority::Normal);
                if (!sres) {
                    ++out_m.materials_failed;
                    errors.push_back("Failed submitting async prewarm for '" + mp.string() + "': " + sres.error().message);
                    continue;
                }
            }

            (void)ren.wait_for_prewarm(0u);
            out_m.hitch = ren.pipeline_hitch_stats();
            const stratum::rhi::PipelineCacheStats pcs = ren.pipeline_cache_stats();
            out_m.pipeline_cache_warm = pcs.warm_loaded;
            out_m.pipeline_cache_bytes = std::max(pcs.loaded_bytes, pcs.live_bytes);
            out_m.materials_prewarmed = static_cast<uint32_t>(out_m.hitch.promoted_pipelines);
            out_m.materials_failed += static_cast<uint32_t>(out_m.hitch.async_jobs_failed);
            if (ren.context().is_initialized()) {
                const auto vrep = ren.context().validation_report();
                out_m.vk_validation_errors = vrep.error_count;
                out_m.vk_sync_errors = vrep.sync_error_count;
            }
            ren.shutdown();
#else
            (void)gpu_selection;
            (void)sync_validation;
            mode = "cpu_only";
            stratum::rhi::PersistentPrewarmCache pcache;
            stratum::rhi::PersistentPrewarmCacheConfig pcfg{};
            pcfg.cache_dir = cache_dir / "prewarm";
            pcfg.enable_disk_persistence = true;
            pcfg.quarantine_corrupt_entries = true;
            pcache.configure(std::move(pcfg));

            stratum::rhi::PipelinePrewarmQueue pqueue;
            pqueue.start(stratum::rhi::PipelinePrewarmQueueConfig{1u, 512u});
            stratum::rhi::PipelineCacheDeviceKey cpu_dev_key{};
            const bool has_glslc = !stratum::scene::find_glslc_executable().empty();

            for (const std::filesystem::path& mp : discovered_materials) {
                auto gres = stratum::scene::load_stmat(mp);
                if (!gres) {
                    ++out_m.materials_failed;
                    errors.push_back("Failed loading .stmat '" + mp.string() + "': " + gres.error().message);
                    continue;
                }
                auto cres = stratum::scene::compile_material_graph(*gres);
                if (!cres) {
                    ++out_m.materials_failed;
                    errors.push_back("Failed compiling .stmat '" + mp.string() + "': " + cres.error().message);
                    continue;
                }
                const uint64_t chash = stratum::fnv1a_64(cres->glsl_fragment_source);
                const uint64_t pstate = stratum::rhi::compute_pipeline_state_hash(cres->alpha_blend, true, true, 0u);
                const stratum::rhi::PrewarmCacheKey ckey = stratum::rhi::make_prewarm_cache_key(
                    chash, cres->graph_hash, pstate, cpu_dev_key);

                stratum::rhi::PrewarmJobRequest req{};
                req.material_id = cres->graph_hash;
                req.dedup_hash = stratum::hash_combine(chash, pstate);
                req.priority = stratum::rhi::PrewarmPriority::Normal;
                req.alpha_blend = cres->alpha_blend;
                req.debug_name = mp.filename().string();
                std::string glsl_copy = std::move(cres->glsl_fragment_source);
                const std::string dbg_copy = req.debug_name;
                const std::filesystem::path shader_dir_copy = cache_dir / "shaders";
                req.compile_fn = [&pcache, ckey, glsl_captured = std::move(glsl_copy), dbg_copy, shader_dir_copy, has_glslc](
                                     const std::atomic<bool>& cancelled) -> stratum::Result<stratum::rhi::PrewarmJobArtifact> {
                    if (cancelled.load(std::memory_order_acquire)) {
                        return std::unexpected(stratum::make_error(stratum::ErrorCode::Internal, "Cancelled"));
                    }
                    auto lres = pcache.lookup(ckey);
                    if (lres.ok()) {
                        stratum::rhi::PrewarmJobArtifact art{};
                        art.spv_words = std::move(lres.entry.spv_words);
                        art.pso_blob = std::move(lres.entry.pso_blob);
                        art.cache_hit = true;
                        return art;
                    }
                    stratum::rhi::PrewarmCacheEntry entry{};
                    if (has_glslc) {
                        stratum::rhi::ShaderCacheConfig scfg{};
                        scfg.cache_dir = shader_dir_copy;
                        scfg.enable_disk_persistence = true;
                        stratum::rhi::ShaderCache local_sc(std::move(scfg));
                        auto spv = stratum::scene::compile_material_glsl_to_spv(glsl_captured, dbg_copy, &local_sc);
                        if (!spv) {
                            return std::unexpected(spv.error());
                        }
                        entry.spv_words = std::move(*spv);
                    } else {
                        entry.pso_blob.assign(glsl_captured.begin(), glsl_captured.end());
                    }
                    if (auto st = pcache.store(ckey, entry); !st) {
                        return std::unexpected(st.error());
                    }
                    stratum::rhi::PrewarmJobArtifact art{};
                    art.spv_words = std::move(entry.spv_words);
                    art.pso_blob = std::move(entry.pso_blob);
                    art.cache_hit = false;
                    return art;
                };
                (void)pqueue.submit(std::move(req));
            }

            (void)pqueue.wait_idle(0u);
            std::vector<stratum::rhi::PrewarmCompletedJob> done;
            (void)pqueue.poll_completed(done);
            for (const auto& j : done) {
                if (j.result.has_value()) {
                    ++out_m.materials_prewarmed;
                } else {
                    ++out_m.materials_failed;
                    errors.push_back("Failed prewarming '" + j.debug_name + "': " + j.result.error().message);
                }
            }
            const auto pqs = pqueue.stats();
            const auto pcs = pcache.stats();
            out_m.hitch.cache_hits = pcs.hits;
            out_m.hitch.cache_misses = pcs.misses;
            out_m.hitch.cache_invalidations = pcs.invalidations;
            out_m.hitch.cache_quarantined = pcs.quarantined;
            out_m.hitch.async_jobs_submitted = pqs.submitted;
            out_m.hitch.async_jobs_completed = pqs.completed;
            out_m.hitch.async_jobs_failed = pqs.failed;
            out_m.hitch.async_jobs_deduped = pqs.deduped;
            out_m.hitch.total_bg_compile_ms = pqs.total_bg_compile_ms;
            out_m.hitch.promoted_pipelines = out_m.materials_prewarmed;
            out_m.pipeline_cache_warm = (pcs.hits > 0ULL && pcs.misses == 0ULL);
            const auto dsum = stratum::rhi::inspect_cache_directory(cache_dir);
            out_m.pipeline_cache_bytes = dsum.prewarm_cache_bytes + dsum.shader_cache_disk_bytes;
            pqueue.shutdown();
#endif

            const auto t1 = std::chrono::steady_clock::now();
            out_m.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out_m.glslc_invocations = stratum::scene::material_glslc_invocation_count() - glslc_before;
            out_m.ok = (out_m.materials_failed == 0u &&
                        out_m.vk_validation_errors == 0ULL &&
                        out_m.vk_sync_errors == 0ULL);
            return out_m.ok;
        };

        (void)run_pass(pass1);
        if (verify_warm && pass1.ok) {
            stratum::rhi::global_shader_cache().clear(false);
            (void)run_pass(pass2);
        }

        pm.unload_all();
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    const bool warm_verified = !verify_warm
        ? true
        : (pass2.ok &&
           pass2.hitch.cache_misses == 0ULL &&
           pass2.hitch.cache_invalidations == 0ULL &&
           pass2.glslc_invocations == 0ULL &&
           (mode == "vulkan"
                ? (pass2.pipeline_cache_warm && pass2.hitch.cache_hits > 0ULL)
                : (discovered_materials.empty() || pass2.hitch.cache_hits >= pass2.materials_prewarmed)));

    bool passed = pass1.ok && (!verify_warm || warm_verified) && (live_bytes == 0ULL);
    if (strict && !errors.empty()) {
        passed = false;
    }

    auto hitch_to_json = [](const stratum::rhi::PipelineHitchStats& ph) -> stratum::scene::JsonValue {
        stratum::scene::JsonValue j = stratum::scene::JsonValue::make_object();
        j.set("cache_hits", ph.cache_hits);
        j.set("cache_misses", ph.cache_misses);
        j.set("cache_invalidations", ph.cache_invalidations);
        j.set("cache_quarantined", ph.cache_quarantined);
        j.set("cache_hit_rate", ph.cache_hit_rate());
        j.set("async_jobs_submitted", ph.async_jobs_submitted);
        j.set("async_jobs_completed", ph.async_jobs_completed);
        j.set("async_jobs_failed", ph.async_jobs_failed);
        j.set("async_jobs_deduped", ph.async_jobs_deduped);
        j.set("async_jobs_cancelled", ph.async_jobs_cancelled);
        j.set("async_jobs_pending", ph.async_jobs_pending);
        j.set("fallback_draws_while_compiling", ph.fallback_draws_while_compiling);
        j.set("sync_compile_stalls", ph.sync_compile_stalls);
        j.set("promoted_pipelines", ph.promoted_pipelines);
        j.set("deferred_pipelines_destroyed", ph.deferred_pipelines_destroyed);
        j.set("max_main_thread_compile_ms", ph.max_main_thread_compile_ms);
        j.set("total_bg_compile_ms", ph.total_bg_compile_ms);
        j.set("p99_frame_ms", ph.p99_frame_ms);
        j.set("p999_frame_ms", ph.p999_frame_ms);
        j.set("hitch_count", ph.hitch_count);
        j.set("hitch_threshold_ms", ph.hitch_threshold_ms);
        j.set("total_frames_recorded", ph.total_frames_recorded);
        return j;
    };

    auto pass_to_json = [&](const PrewarmPassMetrics& pm) -> stratum::scene::JsonValue {
        stratum::scene::JsonValue pj = stratum::scene::JsonValue::make_object();
        pj.set("ok", pm.ok);
        pj.set("pipeline_cache_warm", pm.pipeline_cache_warm);
        pj.set("pipeline_cache_bytes", pm.pipeline_cache_bytes);
        pj.set("materials_prewarmed", static_cast<uint64_t>(pm.materials_prewarmed));
        pj.set("materials_failed", static_cast<uint64_t>(pm.materials_failed));
        pj.set("glslc_invocations", pm.glslc_invocations);
        pj.set("vk_validation_errors", pm.vk_validation_errors);
        pj.set("vk_sync_errors", pm.vk_sync_errors);
        pj.set("elapsed_ms", pm.elapsed_ms);
        pj.set("warm_hit_rate", pm.hitch.cache_hit_rate());
        pj.set("pipeline_hitch", hitch_to_json(pm.hitch));
        return pj;
    };

    if (json_stdout) {
        stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
        root.set("passed", passed);
        root.set("mode", mode);
        root.set("cache_dir", cache_dir.generic_string());
        root.set("gpu_device", gpu_device_name);
        root.set("gpu_vendor_id", static_cast<uint64_t>(gpu_vendor_id));
        root.set("gpu_device_id", static_cast<uint64_t>(gpu_device_id));
        root.set("scenes_scanned", static_cast<uint64_t>(discovered_scenes.size()));
        root.set("materials_discovered", static_cast<uint64_t>(discovered_materials.size()));
        root.set("materials_prewarmed", static_cast<uint64_t>(pass1.materials_prewarmed));
        root.set("materials_failed", static_cast<uint64_t>(pass1.materials_failed));
        root.set("verify_warm", verify_warm);
        root.set("warm_verified", warm_verified);
        root.set("strict", strict);
        root.set("pass1", pass_to_json(pass1));
        if (verify_warm) {
            root.set("pass2", pass_to_json(pass2));
            root.set("pipeline_hitch", hitch_to_json(pass2.hitch));
        } else {
            root.set("pipeline_hitch", hitch_to_json(pass1.hitch));
        }
        const auto dsum = stratum::rhi::inspect_cache_directory(cache_dir);
        stratum::scene::JsonValue dj = stratum::scene::JsonValue::make_object();
        dj.set("pipeline_cache_files", dsum.pipeline_cache_files);
        dj.set("pipeline_cache_bytes", dsum.pipeline_cache_bytes);
        dj.set("prewarm_cache_files", dsum.prewarm_cache_files);
        dj.set("prewarm_cache_bytes", dsum.prewarm_cache_bytes);
        dj.set("shader_cache_files", dsum.shader_cache_files);
        dj.set("shader_cache_disk_bytes", dsum.shader_cache_disk_bytes);
        dj.set("quarantined_files", dsum.quarantined_files);
        root.set("cache_directory", std::move(dj));

        stratum::scene::JsonValue earr = stratum::scene::JsonValue::make_array();
        for (const std::string& e : errors) {
            earr.push_back(e);
        }
        root.set("errors", std::move(earr));
        root.set("live_bytes", live_bytes);

        const std::string txt = stratum::scene::dump_json(root, 2);
        std::fprintf(stdout, "%s\n", txt.c_str());
    } else {
        std::fprintf(stdout,
            "Stratum prewarm-cache (%s, gpu=%s): scenes=%zu materials=%zu prewarmed=%u failed=%u "
            "pass1(hits=%llu, misses=%llu, elapsed=%.2fms)",
            mode.c_str(), gpu_device_name.c_str(),
            discovered_scenes.size(), discovered_materials.size(),
            pass1.materials_prewarmed, pass1.materials_failed,
            static_cast<unsigned long long>(pass1.hitch.cache_hits),
            static_cast<unsigned long long>(pass1.hitch.cache_misses),
            pass1.elapsed_ms);
        if (verify_warm) {
            std::fprintf(stdout,
                " | verify-warm(warm=%s, hits=%llu, misses=%llu, hit_rate=%.1f%%, glslc=%llu, elapsed=%.2fms)",
                warm_verified ? "PASS" : "FAIL",
                static_cast<unsigned long long>(pass2.hitch.cache_hits),
                static_cast<unsigned long long>(pass2.hitch.cache_misses),
                pass2.hitch.cache_hit_rate() * 100.0,
                static_cast<unsigned long long>(pass2.glslc_invocations),
                pass2.elapsed_ms);
        }
        std::fprintf(stdout, " | live_bytes=%llu | %s\n",
                     static_cast<unsigned long long>(live_bytes),
                     passed ? "PASSED" : "FAILED");
    }

    return passed ? 0 : 1;
}

int cmd_info(int argc, char** argv) {
    bool json_out = false;
    bool backends_only = false;
    stratum::rhi::VkDeviceSelection gpu_selection{};
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            std::fprintf(stdout,
                         "Usage: %s info [--backends] [--gpu <sel>] [--json]\n"
                         "  --backends   Display available RHI graphics backends & hardware capabilities\n"
                         "  --gpu <sel>  Select a Vulkan GPU to probe (index, discrete|integrated|cpu, vendor, or name)\n"
                         "  --json       Output structured JSON\n",
                         argc > 0 ? argv[0] : "stratum");
            return 0;
        } else if (arg == "--backends") {
            backends_only = true;
        } else if (arg == "--gpu") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --gpu\n");
                return 2;
            }
            const char* v = argv[++i];
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                std::fprintf(stderr, "Invalid --gpu selector '%s': %s\n", v, parsed.error().message.c_str());
                return 2;
            }
            gpu_selection = *parsed;
        } else if (arg == "--json") {
            json_out = true;
        } else {
            std::fprintf(stderr, "Unknown option for info: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    if (json_out) {
        stratum::set_log_stderr_only(true);
    }

#if defined(STRATUM_NO_VULKAN)
    if (!gpu_selection.is_empty()) {
        std::fprintf(stderr, "Vulkan GPU selector '--gpu %s' is unavailable in CPU-only build\n",
                     gpu_selection.describe().c_str());
        return 1;
    }
    const std::vector<stratum::rhi::VulkanDeviceSummary> vk_devices{};
    const bool vvl_avail = false;
    const bool syncval_avail = false;
    const std::string vvl_desc;
    const uint32_t vvl_spec_ver = 0u;
    const uint32_t vvl_impl_ver = 0u;
    const stratum::rhi::HardwareFeatureReport hw_report =
        stratum::rhi::make_non_vulkan_feature_report("software", "CPU-only build (STRATUM_NO_VULKAN=1)");
#else
    stratum::rhi::register_gpu_rhi_backends();
    const stratum::rhi::VulkanLayerAvailability vvl_info = stratum::rhi::probe_vulkan_validation_layers();
    const bool vvl_avail = vvl_info.validation_layer_available;
    const bool syncval_avail = vvl_info.sync_validation_available;
    const std::string vvl_desc = vvl_info.validation_layer_description;
    const uint32_t vvl_spec_ver = vvl_info.validation_spec_version;
    const uint32_t vvl_impl_ver = vvl_info.validation_impl_version;

    std::vector<stratum::rhi::VulkanDeviceSummary> vk_devices;
    if (auto enum_res = stratum::rhi::enumerate_vulkan_devices()) {
        vk_devices = std::move(*enum_res);
    }

    stratum::rhi::HardwareFeatureReport hw_report{};
    auto probe_rep = stratum::rhi::probe_vulkan_hardware_feature_report(gpu_selection, true);
    if (!probe_rep) {
        const auto env_sel = stratum::rhi::parse_vk_device_selection_from_env();
        const bool env_sel_explicit = !env_sel.has_value() || !env_sel->is_empty();
        if (!gpu_selection.is_empty() || env_sel_explicit) {
            std::fprintf(stderr, "Failed selecting Vulkan GPU: %s\n", probe_rep.error().message.c_str());
            return 1;
        }
        hw_report = stratum::rhi::make_non_vulkan_feature_report("software", probe_rep.error().message);
        hw_report.enumerated_devices = vk_devices;
        hw_report.validation_layer_available = vvl_avail;
        hw_report.sync_validation_available = syncval_avail;
    } else {
        hw_report = std::move(*probe_rep);
        if (vk_devices.empty()) {
            vk_devices = hw_report.enumerated_devices;
        }
    }
#endif

    const stratum::platform::PlatformCapabilities pcaps = stratum::platform::query_platform_capabilities();
    std::vector<stratum::rhi::RhiBackendInfo> backends = stratum::rhi::enumerate_rhi_backends();
#if !defined(STRATUM_NO_VULKAN)
    if (!gpu_selection.is_empty()) {
        const stratum::rhi::RhiBackendInfo sel_vk = stratum::rhi::probe_vulkan_backend(gpu_selection);
        for (auto& b : backends) {
            if (b.kind == stratum::rhi::RhiBackendKind::Vulkan) {
                b = sel_vk;
                break;
            }
        }
    }
#endif
    const stratum::rhi::RhiBackendKind auto_resolved =
        stratum::rhi::resolve_rhi_backend_from(stratum::rhi::RhiBackendKind::Auto, backends);
    const stratum::rhi::ShaderDirResolution shader_dir_res = stratum::rhi::resolve_shader_directory();
    const stratum::rhi::CacheDirectorySummary cache_dir_summary = stratum::rhi::inspect_cache_directory();
    const stratum::rhi::ShaderCacheStats shader_cache_stats = stratum::rhi::global_shader_cache().stats();
    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();

    if (json_out) {
        stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
        if (!backends_only) {
            stratum::scene::JsonValue plat = stratum::scene::JsonValue::make_object();
            plat.set("target", stratum::scene::JsonValue(std::string(stratum::platform::to_string(pcaps.target))));
            plat.set("arch", stratum::scene::JsonValue(pcaps.arch));
            plat.set("dpi_scale", stratum::scene::JsonValue(static_cast<double>(pcaps.dpi_scale)));
            plat.set("cpu_cores", stratum::scene::JsonValue(pcaps.logical_cpu_cores));
            plat.set("has_touch", stratum::scene::JsonValue(pcaps.has_touch));
            plat.set("has_gamepad", stratum::scene::JsonValue(pcaps.has_gamepad));
            plat.set("is_headless_env", stratum::scene::JsonValue(pcaps.is_headless_env));
            plat.set("recommended_backend", stratum::scene::JsonValue(pcaps.recommended_backend));
            root.set("platform", std::move(plat));
        }
        root.set("auto_backend", stratum::scene::JsonValue(std::string(stratum::rhi::to_string(auto_resolved))));
        stratum::scene::JsonValue arr = stratum::scene::JsonValue::make_array();
        for (const auto& b : backends) {
            stratum::scene::JsonValue bj = stratum::scene::JsonValue::make_object();
            bj.set("name", stratum::scene::JsonValue(b.name));
            bj.set("compiled_in", stratum::scene::JsonValue(b.compiled_in));
            bj.set("runtime_available", stratum::scene::JsonValue(b.runtime_available));
            bj.set("device_name", stratum::scene::JsonValue(b.caps.device_name));
            bj.set("api_version", stratum::scene::JsonValue(b.caps.api_version));
            bj.set("driver_info", stratum::scene::JsonValue(b.caps.driver_info));
            bj.set("dedicated_vram_bytes", stratum::scene::JsonValue(b.caps.dedicated_vram_bytes));
            bj.set("hardware_accelerated", stratum::scene::JsonValue(b.caps.hardware_accelerated));
            bj.set("supports_mesh_shaders", stratum::scene::JsonValue(b.caps.supports_mesh_shaders));
            bj.set("supports_ray_tracing", stratum::scene::JsonValue(b.caps.supports_ray_tracing));
            bj.set("supports_bindless", stratum::scene::JsonValue(b.caps.supports_bindless));
            bj.set("detail", stratum::scene::JsonValue(b.detail));
            arr.array_val.push_back(std::move(bj));
        }
        root.set("backends", std::move(arr));

        stratum::scene::JsonValue vk_arr = stratum::scene::JsonValue::make_array();
        for (const auto& d : vk_devices) {
            if (auto parsed = stratum::scene::parse_json(stratum::rhi::to_json(d, 0))) {
                vk_arr.array_val.push_back(std::move(*parsed));
            }
        }
        root.set("vulkan_devices", std::move(vk_arr));

        if (hw_report.selected_device.has_value()) {
            if (auto parsed = stratum::scene::parse_json(stratum::rhi::to_json(*hw_report.selected_device, 0))) {
                root.set("selected_gpu", std::move(*parsed));
            }
        } else {
            root.set("selected_gpu", stratum::scene::JsonValue(nullptr));
        }

        {
            stratum::scene::JsonValue vlj = stratum::scene::JsonValue::make_object();
            vlj.set("validation_layer_available", stratum::scene::JsonValue(vvl_avail));
            vlj.set("sync_validation_available", stratum::scene::JsonValue(syncval_avail));
            vlj.set("description", stratum::scene::JsonValue(vvl_desc));
            vlj.set("spec_version", stratum::scene::JsonValue(vvl_spec_ver));
            vlj.set("impl_version", stratum::scene::JsonValue(vvl_impl_ver));
            root.set("validation_layers", std::move(vlj));
        }
        {
            stratum::scene::JsonValue upj = stratum::scene::JsonValue::make_object();
            upj.set("ngx_runtime_detected", stratum::scene::JsonValue(hw_report.upscaler_ngx_detected));
            upj.set("ngx_dlss_supported", stratum::scene::JsonValue(hw_report.upscaler_dlss_supported));
            upj.set("fsr_runtime_detected", stratum::scene::JsonValue(hw_report.upscaler_fsr_detected));
            upj.set("fsr_supported", stratum::scene::JsonValue(hw_report.upscaler_fsr_supported));
            upj.set("xess_runtime_detected", stratum::scene::JsonValue(hw_report.upscaler_xess_detected));
            upj.set("xess_supported", stratum::scene::JsonValue(hw_report.upscaler_xess_supported));
            upj.set("requested", stratum::scene::JsonValue(hw_report.upscaler_requested));
            upj.set("active", stratum::scene::JsonValue(hw_report.upscaler_active));
            upj.set("quality", stratum::scene::JsonValue(hw_report.upscaler_quality));
            upj.set("render_width", stratum::scene::JsonValue(static_cast<uint64_t>(hw_report.upscaler_render_width)));
            upj.set("render_height", stratum::scene::JsonValue(static_cast<uint64_t>(hw_report.upscaler_render_height)));
            upj.set("display_width", stratum::scene::JsonValue(static_cast<uint64_t>(hw_report.upscaler_display_width)));
            upj.set("display_height", stratum::scene::JsonValue(static_cast<uint64_t>(hw_report.upscaler_display_height)));
            upj.set("mip_lod_bias", stratum::scene::JsonValue(static_cast<double>(hw_report.upscaler_mip_lod_bias)));
            upj.set("jitter_phase_count", stratum::scene::JsonValue(static_cast<uint64_t>(hw_report.upscaler_jitter_phase_count)));
            upj.set("fallback_active", stratum::scene::JsonValue(hw_report.upscaler_telemetry.fallback_active));
            upj.set("fallback_reason", stratum::scene::JsonValue(hw_report.upscaler_telemetry.fallback_reason));
            upj.set("dispatch_failures", stratum::scene::JsonValue(hw_report.upscaler_telemetry.dispatch_failures));
            upj.set("consecutive_failures", stratum::scene::JsonValue(static_cast<uint64_t>(hw_report.upscaler_telemetry.consecutive_failures)));
            upj.set("recovery_fallbacks", stratum::scene::JsonValue(hw_report.upscaler_telemetry.recovery_fallbacks));
            upj.set("history_resets", stratum::scene::JsonValue(hw_report.upscaler_telemetry.history_resets));
            upj.set("circuit_breaker_threshold", stratum::scene::JsonValue(static_cast<uint64_t>(hw_report.upscaler_telemetry.circuit_breaker_threshold)));
            upj.set("circuit_breaker_tripped", stratum::scene::JsonValue(hw_report.upscaler_telemetry.circuit_breaker_tripped));
            upj.set("last_error_code", stratum::scene::JsonValue(hw_report.upscaler_telemetry.last_error_code));
            upj.set("last_error_message", stratum::scene::JsonValue(hw_report.upscaler_telemetry.last_error_message));
            stratum::scene::JsonValue uarr = stratum::scene::JsonValue::make_array();
            for (const auto& u : hw_report.upscalers) {
                stratum::scene::JsonValue uo = stratum::scene::JsonValue::make_object();
                uo.set("name", stratum::scene::JsonValue(u.name));
                uo.set("runtime_library_found", stratum::scene::JsonValue(u.runtime_library_found));
                uo.set("sdk_payload_present", stratum::scene::JsonValue(u.sdk_payload_present));
                uo.set("hardware_supported", stratum::scene::JsonValue(u.hardware_supported));
                uo.set("requested", stratum::scene::JsonValue(u.requested));
                uo.set("active", stratum::scene::JsonValue(u.active));
                uo.set("fallback_active", stratum::scene::JsonValue(u.fallback_active));
                uo.set("active_path", stratum::scene::JsonValue(u.active_path));
                uo.set("render_resolution", stratum::scene::JsonValue(std::format("{}x{}", u.render_width, u.render_height)));
                uo.set("display_resolution", stratum::scene::JsonValue(std::format("{}x{}", u.display_width, u.display_height)));
                uo.set("mip_lod_bias", stratum::scene::JsonValue(static_cast<double>(u.mip_lod_bias)));
                uo.set("jitter_phase_count", stratum::scene::JsonValue(static_cast<uint64_t>(u.jitter_phase_count)));
                uo.set("reason", stratum::scene::JsonValue(u.reason));
                uarr.array_val.push_back(std::move(uo));
            }
            upj.set("upscalers", std::move(uarr));
            root.set("upscaler_probe", std::move(upj));
        }
        if (auto parsed_rep = stratum::scene::parse_json(stratum::rhi::to_json(hw_report, 0))) {
            root.set("hardware_feature_report", std::move(*parsed_rep));
        }

        root.set("shader_dir", stratum::scene::JsonValue(shader_dir_res.directory.string()));
        root.set("shader_dir_source", stratum::scene::JsonValue(std::string(stratum::rhi::to_string(shader_dir_res.source))));
        {
            stratum::scene::JsonValue cj = stratum::scene::JsonValue::make_object();
            cj.set("cache_dir", stratum::scene::JsonValue(cache_dir_summary.cache_dir.string()));
            cj.set("shader_cache_dir", stratum::scene::JsonValue(cache_dir_summary.shader_cache_dir.string()));
            cj.set("pipeline_cache_warm", stratum::scene::JsonValue(cache_dir_summary.pipeline_cache_warm));
            cj.set("pipeline_cache_files", stratum::scene::JsonValue(cache_dir_summary.pipeline_cache_files));
            cj.set("pipeline_cache_bytes", stratum::scene::JsonValue(cache_dir_summary.pipeline_cache_bytes));
            cj.set("shader_cache_files", stratum::scene::JsonValue(cache_dir_summary.shader_cache_files));
            cj.set("shader_cache_disk_bytes", stratum::scene::JsonValue(cache_dir_summary.shader_cache_disk_bytes));
            cj.set("shader_cache_hits", stratum::scene::JsonValue(shader_cache_stats.hits));
            cj.set("shader_cache_misses", stratum::scene::JsonValue(shader_cache_stats.misses));
            cj.set("shader_cache_disk_loads", stratum::scene::JsonValue(shader_cache_stats.disk_loads));
            cj.set("shader_cache_disk_writes", stratum::scene::JsonValue(shader_cache_stats.disk_writes));
            cj.set("shader_cache_corrupt_discards", stratum::scene::JsonValue(shader_cache_stats.corrupt_discards));
            cj.set("shader_cache_cached_bytes", stratum::scene::JsonValue(shader_cache_stats.cached_bytes));
            root.set("cache", std::move(cj));
        }
        root.set("live_bytes", stratum::scene::JsonValue(live_bytes));
        const std::string out = stratum::scene::dump_json(root, 2);
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fputc('\n', stdout);
    } else {
        if (!backends_only) {
            std::printf("Platform: %s (%s) | cores=%u | dpi=%.2f | headless_env=%s | recommended=%s | auto=%s\n",
                        std::string(stratum::platform::to_string(pcaps.target)).c_str(),
                        pcaps.arch.c_str(),
                        pcaps.logical_cpu_cores,
                        static_cast<double>(pcaps.dpi_scale),
                        pcaps.is_headless_env ? "true" : "false",
                        pcaps.recommended_backend.c_str(),
                        std::string(stratum::rhi::to_string(auto_resolved)).c_str());
            std::printf("Shaders: %s (source=%s)\n",
                        shader_dir_res.directory.empty() ? "<embedded>" : shader_dir_res.directory.string().c_str(),
                        std::string(stratum::rhi::to_string(shader_dir_res.source)).c_str());
            std::printf("Cache: %s | pipeline_cache=%s (%llu files, %llu bytes) | shader_cache=%llu files (%llu disk bytes, hits=%llu, misses=%llu)\n",
                        cache_dir_summary.cache_dir.empty() ? "<disabled>" : cache_dir_summary.cache_dir.string().c_str(),
                        cache_dir_summary.pipeline_cache_warm ? "warm" : "cold",
                        static_cast<unsigned long long>(cache_dir_summary.pipeline_cache_files),
                        static_cast<unsigned long long>(cache_dir_summary.pipeline_cache_bytes),
                        static_cast<unsigned long long>(cache_dir_summary.shader_cache_files),
                        static_cast<unsigned long long>(cache_dir_summary.shader_cache_disk_bytes),
                        static_cast<unsigned long long>(shader_cache_stats.hits),
                        static_cast<unsigned long long>(shader_cache_stats.misses));
        }
        std::printf("RHI Backends (auto -> %s):\n",
                    std::string(stratum::rhi::to_string(auto_resolved)).c_str());
        for (const auto& b : backends) {
            std::printf("  - %-10s compiled=%-5s available=%-5s hw=%-5s | %s\n",
                        b.name.c_str(),
                        b.compiled_in ? "true" : "false",
                        b.runtime_available ? "true" : "false",
                        b.caps.hardware_accelerated ? "true" : "false",
                        b.detail.c_str());
        }
        std::printf("Vulkan Devices (%zu):\n", vk_devices.size());
        for (const auto& d : vk_devices) {
            const double vram_mib = static_cast<double>(d.dedicated_vram_bytes) / (1024.0 * 1024.0);
            const bool is_sel = hw_report.selected_device.has_value() &&
                                hw_report.selected_device->index == d.index;
            std::printf("  %s [%u] %s | type=%s | vendor=0x%04X (%s) | driver=%s (%s) | vk=%s | conf=%s | vram=%.0f MiB\n",
                        is_sel ? "*" : " ",
                        d.index,
                        d.device_name.c_str(),
                        d.device_type_name.c_str(),
                        d.vendor_id,
                        d.vendor_name.c_str(),
                        d.driver_name.c_str(),
                        d.driver_info.c_str(),
                        d.api_version.c_str(),
                        d.conformance_version.c_str(),
                        vram_mib);
        }
        std::printf("Validation Layers: vvl=%s | sync_validation=%s | Upscaler Probe: ngx=%s (dlss=%s) fsr=%s (ok=%s) xess=%s (ok=%s) native_tsr=ready\n",
                    vvl_avail ? "true" : "false",
                    syncval_avail ? "true" : "false",
                    hw_report.upscaler_ngx_detected ? "true" : "false",
                    hw_report.upscaler_dlss_supported ? "true" : "false",
                    hw_report.upscaler_fsr_detected ? "true" : "false",
                    hw_report.upscaler_fsr_supported ? "true" : "false",
                    hw_report.upscaler_xess_detected ? "true" : "false",
                    hw_report.upscaler_xess_supported ? "true" : "false");
        std::printf("Hardware Features (%zu tracks): active=%u fallback=%u supported_inactive=%u unsupported=%u\n",
                    hw_report.features.size(),
                    hw_report.count_by_state(stratum::rhi::FeatureState::Active),
                    hw_report.count_by_state(stratum::rhi::FeatureState::FallbackActive),
                    hw_report.count_by_state(stratum::rhi::FeatureState::SupportedInactive),
                    hw_report.count_by_state(stratum::rhi::FeatureState::Unsupported));
        std::printf("MemoryTracker | live_bytes=%llu\n", static_cast<unsigned long long>(live_bytes));
    }

    return live_bytes == 0ULL ? 0 : 1;
}

int cmd_crash_dump(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path out_path;
    std::filesystem::path crash_dir;
    std::filesystem::path scene_breadcrumb;
    std::string reason = "cli.crash_dump";
    std::string test_signal;
    bool json_out = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            std::fprintf(stdout,
                         "Usage: %.*s crash-dump [options]\n"
                         "  --out <path>                Output .stcrash.json path for non-fatal diagnostic snapshot\n"
                         "  --crash-dir <dir>           Override directory for fatal crash reports (default STRATUM_CRASH_DIR or temp)\n"
                         "  --reason <text>             Diagnostic snapshot reason string (default cli.crash_dump)\n"
                         "  --scene <path>              Optional scene breadcrumb to record before capture/signal\n"
                         "  --test-signal <abort|segv>  Trigger a controlled fatal signal to verify crash handler\n"
                         "  --json                      Output structured RFC-8259 JSON summary to stdout\n"
                         "  -h, --help                  Show this help message\n",
                         static_cast<int>(argv0.size()), argv0.data());
            return 0;
        } else if (arg == "--out") {
            const char* v = need_val(arg);
            if (!v) return 2;
            out_path = v;
        } else if (arg == "--crash-dir") {
            const char* v = need_val(arg);
            if (!v) return 2;
            crash_dir = v;
        } else if (arg == "--reason") {
            const char* v = need_val(arg);
            if (!v) return 2;
            reason = v;
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            scene_breadcrumb = v;
        } else if (arg == "--test-signal") {
            const char* v = need_val(arg);
            if (!v) return 2;
            test_signal = v;
        } else if (arg == "--json") {
            json_out = true;
        } else {
            std::fprintf(stderr, "Unknown option for crash-dump: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    if (json_out) {
        stratum::set_log_stderr_only(true);
    }

    if (!crash_dir.empty()) {
        stratum::core::CrashReporterConfig crcfg{};
        crcfg.crash_dir = crash_dir;
        if (auto st = stratum::core::install_crash_reporter(crcfg); !st) {
            std::fprintf(stderr, "Failed configuring crash reporter dir: %s\n", st.error().message.c_str());
            return 1;
        }
    }

    if (!scene_breadcrumb.empty()) {
        stratum::core::set_crash_breadcrumb(stratum::core::CrashBreadcrumbField::ScenePath, scene_breadcrumb.string());
    }
    stratum::core::set_crash_breadcrumb(stratum::core::CrashBreadcrumbField::Backend, "cli");

    if (!test_signal.empty()) {
        stratum::core::set_crash_breadcrumb(stratum::core::CrashBreadcrumbField::LastAction, "cli.crash-dump.test-signal");
        stratum::core::log_warn("CrashDump", "Triggering controlled test crash signal: {}", test_signal);
        auto sig_st = stratum::core::trigger_test_crash_signal(test_signal);
        if (!sig_st) {
            std::fprintf(stderr, "crash-dump --test-signal failed: %s\n", sig_st.error().message.c_str());
            return 2;
        }
        return 1;
    }

    stratum::core::set_crash_breadcrumb(stratum::core::CrashBreadcrumbField::LastAction, "cli.crash-dump.snapshot");
    if (out_path.empty()) {
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const std::filesystem::path dir = !crash_dir.empty()
            ? crash_dir
            : stratum::core::crash_reporter_dir();
        out_path = dir / ("snapshot_" + std::to_string(static_cast<uint64_t>(now_ms)) +
                          "_" + std::to_string(stratum::core::os_pid()) + ".stcrash.json");
    }

    stratum::core::log_info("CrashDump", "Capturing non-fatal diagnostic snapshot: {}", out_path.string());
    auto snap_res = stratum::core::capture_diagnostic_snapshot(out_path, reason);
    if (!snap_res) {
        std::fprintf(stderr, "Diagnostic snapshot failed: %s\n", snap_res.error().message.c_str());
        return 1;
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (json_out) {
        stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
        root.set("ok", stratum::scene::JsonValue(live_bytes == 0ULL));
        root.set("output_path", stratum::scene::JsonValue(snap_res->output_path.string()));
        root.set("reason", stratum::scene::JsonValue(reason));
        root.set("fatal", stratum::scene::JsonValue(false));
        root.set("pid", stratum::scene::JsonValue(snap_res->pid));
        root.set("timestamp_unix_ms", stratum::scene::JsonValue(snap_res->timestamp_unix_ms));
        root.set("stack_frame_count", stratum::scene::JsonValue(static_cast<uint64_t>(snap_res->stack_frame_count)));
        root.set("log_entry_count", stratum::scene::JsonValue(static_cast<uint64_t>(snap_res->log_entry_count)));
        root.set("total_live_bytes", stratum::scene::JsonValue(snap_res->total_live_bytes));
        root.set("process_rss_bytes", stratum::scene::JsonValue(snap_res->process_rss_bytes));
        root.set("profiler_included", stratum::scene::JsonValue(snap_res->profiler_included));
        root.set("live_bytes", stratum::scene::JsonValue(live_bytes));
        const std::string out = stratum::scene::dump_json(root, 2);
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fputc('\n', stdout);
    } else {
        std::printf("StratumCrashDump | out=%s | fatal=false | frames=%u | logs=%u | rss=%llu | live_bytes=%llu\n",
                    snap_res->output_path.string().c_str(),
                    snap_res->stack_frame_count,
                    snap_res->log_entry_count,
                    static_cast<unsigned long long>(snap_res->process_rss_bytes),
                    static_cast<unsigned long long>(live_bytes));
    }
    return live_bytes == 0ULL ? 0 : 1;
}

void print_material_debug_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s material-debug <file.stmat> [options]\n"
        "  --solo-node <id|name>  Compile solo unlit preview for a specific node id or name\n"
        "  --solo-pin <pin>       Optional specific output pin when --solo-node is set\n"
        "  --false-color          Use false-color ramp for scalar solo-node previews\n"
        "  --dump-glsl <path>     Write line-mapped GLSL 460 fragment source to <path>\n"
        "  --disasm               Include SPIR-V disassembly output\n"
        "  --complexity           Compile SPIR-V and report ALU/SFU/tex/branch/VGPR complexity\n"
        "  --target <lang>        Emit cross-compiled preview: glsl|hlsl|msl|wgsl|all\n"
        "  --require-spirv        Fail with non-zero exit if SPIR-V compilation is unavailable\n"
        "  --non-bindless         Generate 64-slot non-bindless GLSL fallback variant\n"
        "  --json                 Emit structured JSON report to stdout\n"
        "  --plugin <path>        Load a Stratum plugin shared library (repeatable)\n"
        "  -h, --help             Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

int cmd_material_debug(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path stmat_path;
    std::string solo_node_spec;
    std::string solo_pin;
    bool false_color = false;
    std::filesystem::path dump_glsl_path;
    bool want_disasm = false;
    bool want_complexity = false;
    bool require_spirv = false;
    std::string cross_target;
    bool bindless = true;
    bool json_out = false;
    std::vector<std::filesystem::path> plugin_paths = global_plugins;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_material_debug_usage(stdout, argv0);
            return 0;
        } else if (arg == "--solo-node") {
            const char* v = need_val(arg);
            if (!v) return 2;
            solo_node_spec = v;
        } else if (arg == "--solo-pin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            solo_pin = v;
        } else if (arg == "--false-color") {
            false_color = true;
        } else if (arg == "--dump-glsl") {
            const char* v = need_val(arg);
            if (!v) return 2;
            dump_glsl_path = v;
        } else if (arg == "--disasm") {
            want_disasm = true;
        } else if (arg == "--complexity") {
            want_complexity = true;
        } else if (arg == "--target") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cross_target = v;
        } else if (arg == "--require-spirv") {
            require_spirv = true;
        } else if (arg == "--non-bindless") {
            bindless = false;
        } else if (arg == "--json") {
            json_out = true;
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            plugin_paths.emplace_back(v);
        } else if (!arg.empty() && arg.front() == '-') {
            std::fprintf(stderr, "Unknown option for material-debug: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_material_debug_usage(stderr, argv0);
            return 2;
        } else if (stmat_path.empty()) {
            stmat_path = arg;
        } else {
            std::fprintf(stderr, "Unexpected positional argument: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    if (stmat_path.empty()) {
        std::fprintf(stderr, "material-debug requires a <file.stmat> path\n");
        print_material_debug_usage(stderr, argv0);
        return 2;
    }

    auto emit_json_error = [&](const std::string& err_msg, const std::string& mat_name = {}) {
        stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
        root.set("ok", false);
        root.set("path", stmat_path.string());
        if (!mat_name.empty()) {
            root.set("name", mat_name);
        }
        root.set("error", err_msg);
        const std::string txt = stratum::scene::dump_json(root, 2);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        std::fputc('\n', stdout);
    };

    if (!cross_target.empty() &&
        cross_target != "glsl" && cross_target != "hlsl" &&
        cross_target != "msl" && cross_target != "wgsl" && cross_target != "all") {
        const std::string err = "Invalid --target '" + cross_target +
                                "' (expected glsl, hlsl, msl, wgsl, or all)";
        if (json_out) {
            emit_json_error(err);
        } else {
            std::fprintf(stderr, "%s\n", err.c_str());
        }
        return 2;
    }

    struct ScopedStderrLogGuard {
        bool active = false;
        explicit ScopedStderrLogGuard(bool enable) : active(enable) {
            if (active) stratum::set_log_stderr_only(true);
        }
        ~ScopedStderrLogGuard() {
            if (active) stratum::set_log_stderr_only(false);
        }
    } stderr_log_guard(json_out);

    int exit_code = 0;
    {
        stratum::plugin::PluginManager pm;
        for (const std::filesystem::path& pp : plugin_paths) {
            if (auto pres = pm.load_plugin(pp); !pres) {
                const std::string err = "Failed loading plugin '" + pp.string() + "': " + pres.error().message;
                if (json_out) {
                    emit_json_error(err);
                } else {
                    std::fprintf(stderr, "%s\n", err.c_str());
                }
                pm.unload_all();
                return 1;
            }
        }

        auto loaded = stratum::scene::load_stmat(stmat_path);
        if (!loaded) {
            if (json_out) {
                emit_json_error(loaded.error().message);
            } else {
                std::fprintf(stderr, "Failed loading '%s': %s\n",
                             stmat_path.string().c_str(), loaded.error().message.c_str());
            }
            pm.unload_all();
            return 1;
        }

        const stratum::scene::MaterialGraph& graph = *loaded;
        stratum::scene::MaterialCompileOptions opts{};
        opts.bindless_textures = bindless;
        opts.nextgen_outputs = true;
        opts.debug_preview_false_color = false_color;

        std::string solo_node_name;
        if (!solo_node_spec.empty()) {
            auto nid = stratum::scene::resolve_material_node_id(graph, solo_node_spec);
            if (!nid) {
                const std::string err = "Unknown --solo-node '" + solo_node_spec +
                                        "' in material '" + graph.name + "'";
                if (json_out) {
                    emit_json_error(err, graph.name);
                } else {
                    std::fprintf(stderr, "%s\n", err.c_str());
                }
                pm.unload_all();
                return 2;
            }
            opts.debug_preview_node_id = *nid;
            opts.debug_preview_pin = solo_pin;
            for (const auto& n : graph.nodes) {
                if (n.id == *nid) {
                    solo_node_name = n.name;
                    break;
                }
            }
        }

        auto compiled = stratum::scene::compile_material_graph(graph, opts);
        if (!compiled) {
            if (json_out) {
                stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
                root.set("ok", false);
                root.set("path", stmat_path.string());
                root.set("name", graph.name);
                root.set("error", compiled.error().message);
                const std::string txt = stratum::scene::dump_json(root, 2);
                std::fwrite(txt.data(), 1, txt.size(), stdout);
                std::fputc('\n', stdout);
            } else {
                std::fprintf(stderr, "Failed compiling '%s': %s\n",
                             graph.name.c_str(), compiled.error().message.c_str());
            }
            pm.unload_all();
            return 1;
        }

        if (!dump_glsl_path.empty()) {
            std::error_code ec;
            if (dump_glsl_path.has_parent_path()) {
                std::filesystem::create_directories(dump_glsl_path.parent_path(), ec);
            }
            std::ofstream ofs(dump_glsl_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                std::fprintf(stderr, "Failed writing GLSL dump to '%s'\n", dump_glsl_path.string().c_str());
                pm.unload_all();
                return 1;
            }
            ofs.write(compiled->glsl_fragment_source.data(),
                      static_cast<std::streamsize>(compiled->glsl_fragment_source.size()));
            if (!ofs.good()) {
                std::fprintf(stderr, "Failed flushing GLSL dump to '%s'\n", dump_glsl_path.string().c_str());
                pm.unload_all();
                return 1;
            }
        }

        std::vector<stratum::scene::MaterialCompileDiagnostic> diagnostics;
        std::string raw_glslc_out;
        bool cache_hit = false;
        bool spirv_compiled = false;
        std::vector<uint32_t> spv_words;
        stratum::rhi::ShaderComplexityStats cpx{};
        std::string disasm_text;
        stratum::rhi::ShaderMultiTargetPreview multi{};

        const bool glslc_available = !stratum::scene::find_glslc_executable().empty();
        const bool has_cached_spv = stratum::scene::has_cached_material_spv(compiled->glsl_fragment_source);
        const bool can_compile_spv = glslc_available || has_cached_spv;
        const bool want_spv = require_spirv || want_complexity || want_disasm ||
                              (!cross_target.empty() && cross_target != "glsl") || can_compile_spv;
        std::string spirv_skipped_reason;

        if (want_spv && can_compile_spv) {
            auto spv = stratum::scene::compile_material_glsl_to_spv_with_diagnostics(
                compiled->glsl_fragment_source,
                compiled->line_map,
                diagnostics,
                &raw_glslc_out,
                stmat_path.filename().string(),
                nullptr,
                &cache_hit);
            if (spv) {
                spirv_compiled = true;
                spv_words = std::move(*spv);
                if (auto cr = stratum::rhi::analyze_spirv_complexity(spv_words); cr) {
                    cpx = *cr;
                }
                if (want_disasm) {
                    if (auto dr = stratum::rhi::disassemble_spirv(spv_words, false); dr) {
                        disasm_text = std::move(*dr);
                    }
                }
                if (!cross_target.empty()) {
                    if (auto mr = stratum::rhi::inspect_spirv_multi_target(spv_words, false, true, false); mr) {
                        multi = std::move(*mr);
                    }
                }
            } else {
                if (diagnostics.empty()) {
                    diagnostics.push_back(stratum::scene::MaterialCompileDiagnostic{
                        0u, "", 0u, stratum::scene::MaterialDiagnosticSeverity::Error, spv.error().message
                    });
                }
                exit_code = 1;
            }
        } else if (!can_compile_spv) {
            spirv_skipped_reason = "glslc_unavailable";
            if (require_spirv) {
                diagnostics.push_back(stratum::scene::MaterialCompileDiagnostic{
                    0u, "", 0u, stratum::scene::MaterialDiagnosticSeverity::Error,
                    "SPIR-V compilation required (--require-spirv) but glslc compiler was not found on PATH"
                });
                exit_code = 1;
            }
        }

        if (json_out) {
            stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
            root.set("ok", exit_code == 0);
            root.set("valid", exit_code == 0);
            root.set("path", stmat_path.string());
            root.set("name", graph.name);
            root.set("version", static_cast<uint64_t>(graph.version));
            root.set("graph_hash", std::format("{:016x}", compiled->graph_hash));
            root.set("node_count", static_cast<uint64_t>(compiled->node_count));
            root.set("link_count", static_cast<uint64_t>(compiled->link_count));
            root.set("solo_node_id", static_cast<uint64_t>(compiled->solo_preview_node_id));
            root.set("solo_node_name", solo_node_name);
            root.set("solo_pin", compiled->solo_preview_pin);
            root.set("glslc_available", glslc_available);
            root.set("spirv_compiled", spirv_compiled);
            root.set("spirv_skipped_reason", spirv_skipped_reason);
            root.set("spirv_words", static_cast<uint64_t>(spv_words.size()));
            root.set("cache_hit", cache_hit);
            if (!dump_glsl_path.empty()) {
                root.set("glsl_dump_path", dump_glsl_path.string());
            }

            stratum::scene::JsonValue params_arr = stratum::scene::JsonValue::make_array();
            for (const auto& ps : compiled->parameter_slots) {
                stratum::scene::JsonValue pj = stratum::scene::JsonValue::make_object();
                pj.set("name", ps.name);
                pj.set("node_id", static_cast<uint64_t>(ps.node_id));
                pj.set("slot_index", static_cast<uint64_t>(ps.slot_index));
                pj.set("type", std::string(stratum::scene::material_pin_type_name(ps.type)));
                stratum::scene::JsonValue dv = stratum::scene::JsonValue::make_array();
                dv.push_back(ps.default_value.x);
                dv.push_back(ps.default_value.y);
                dv.push_back(ps.default_value.z);
                dv.push_back(ps.default_value.w);
                pj.set("default_value", std::move(dv));
                params_arr.push_back(std::move(pj));
            }
            root.set("parameter_slots", std::move(params_arr));

            stratum::scene::JsonValue lm_arr = stratum::scene::JsonValue::make_array();
            for (const auto& e : compiled->line_map) {
                stratum::scene::JsonValue ej = stratum::scene::JsonValue::make_object();
                ej.set("glsl_line_start", static_cast<uint64_t>(e.glsl_line_start));
                ej.set("glsl_line_end", static_cast<uint64_t>(e.glsl_line_end));
                ej.set("node_id", static_cast<uint64_t>(e.node_id));
                ej.set("node_name", e.node_name);
                ej.set("section", e.section);
                lm_arr.push_back(std::move(ej));
            }
            root.set("line_map", std::move(lm_arr));

            stratum::scene::JsonValue diag_arr = stratum::scene::JsonValue::make_array();
            for (const auto& d : diagnostics) {
                stratum::scene::JsonValue dj = stratum::scene::JsonValue::make_object();
                dj.set("node_id", static_cast<uint64_t>(d.node_id));
                dj.set("node_name", d.node_name);
                dj.set("glsl_line", static_cast<uint64_t>(d.glsl_line));
                dj.set("severity", std::string(stratum::scene::material_diagnostic_severity_name(d.severity)));
                dj.set("message", d.message);
                diag_arr.push_back(std::move(dj));
            }
            root.set("diagnostics", std::move(diag_arr));

            if (spirv_compiled) {
                stratum::scene::JsonValue cj = stratum::scene::JsonValue::make_object();
                cj.set("tier", std::string(stratum::rhi::shader_complexity_tier_name(cpx.tier)));
                cj.set("normalized_heat", static_cast<double>(cpx.normalized_heat));
                cj.set("weighted_cost", static_cast<double>(cpx.weighted_cost));
                cj.set("spirv_words", static_cast<uint64_t>(cpx.spirv_word_count));
                cj.set("ssa_id_bound", static_cast<uint64_t>(cpx.ssa_id_bound));
                cj.set("total_instructions", static_cast<uint64_t>(cpx.total_instructions));
                cj.set("alu_ops", static_cast<uint64_t>(cpx.alu_ops));
                cj.set("sfu_ops", static_cast<uint64_t>(cpx.sfu_ops));
                cj.set("texture_fetches", static_cast<uint64_t>(cpx.texture_fetches));
                cj.set("memory_ops", static_cast<uint64_t>(cpx.memory_ops));
                cj.set("branch_ops", static_cast<uint64_t>(cpx.branch_ops));
                cj.set("estimated_vgprs", static_cast<uint64_t>(cpx.estimated_vgprs));
                root.set("complexity", std::move(cj));
            }
            if (want_disasm && !disasm_text.empty()) {
                root.set("disassembly", disasm_text);
            }
            if (!cross_target.empty() && spirv_compiled) {
                stratum::scene::JsonValue ctj = stratum::scene::JsonValue::make_object();
                if (cross_target == "glsl" || cross_target == "all") ctj.set("glsl460", multi.glsl_preview);
                if (cross_target == "hlsl" || cross_target == "all") ctj.set("hlsl_sm6", multi.hlsl_preview);
                if (cross_target == "msl"  || cross_target == "all") ctj.set("msl23", multi.msl_preview);
                if (cross_target == "wgsl" || cross_target == "all") ctj.set("wgsl", multi.wgsl_preview);
                root.set("cross_targets", std::move(ctj));
            }

            const std::string out = stratum::scene::dump_json(root, 2);
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::printf("MaterialDebug | name=%s v%u | hash=%016llx | nodes=%u links=%u params=%zu | solo=%u(%s)\n",
                        graph.name.c_str(), graph.version,
                        static_cast<unsigned long long>(compiled->graph_hash),
                        compiled->node_count, compiled->link_count, compiled->parameter_slots.size(),
                        compiled->solo_preview_node_id,
                        solo_node_name.empty() ? "none" : solo_node_name.c_str());
            if (!dump_glsl_path.empty()) {
                std::printf("  GLSL dumped -> %s (%zu bytes, %zu provenance spans)\n",
                            dump_glsl_path.string().c_str(),
                            compiled->glsl_fragment_source.size(),
                            compiled->line_map.size());
            }
            if (spirv_compiled) {
                std::printf("  SPIR-V: %zu words (cache=%s) | tier=%.*s heat=%.3f cost=%.1f | ops=%u alu=%u sfu=%u tex=%u br=%u vgpr=%u\n",
                            spv_words.size(), cache_hit ? "hit" : "miss",
                            static_cast<int>(stratum::rhi::shader_complexity_tier_name(cpx.tier).size()),
                            stratum::rhi::shader_complexity_tier_name(cpx.tier).data(),
                            cpx.normalized_heat, cpx.weighted_cost,
                            cpx.total_instructions, cpx.alu_ops, cpx.sfu_ops,
                            cpx.texture_fetches, cpx.branch_ops, cpx.estimated_vgprs);
            } else if (!spirv_skipped_reason.empty()) {
                std::printf("  SPIR-V: skipped (%s)\n", spirv_skipped_reason.c_str());
            }
            for (const auto& d : diagnostics) {
                std::printf("  [%.*s] node=%u(%s) line=%u: %s\n",
                            static_cast<int>(stratum::scene::material_diagnostic_severity_name(d.severity).size()),
                            stratum::scene::material_diagnostic_severity_name(d.severity).data(),
                            d.node_id, d.node_name.c_str(), d.glsl_line, d.message.c_str());
            }
            if (want_disasm && !disasm_text.empty()) {
                std::printf("\n--- SPIR-V Disassembly ---\n%s\n", disasm_text.c_str());
            }
            if (cross_target == "glsl" || cross_target == "all") {
                std::printf("\n--- Generated GLSL (Line-Mapped) ---\n%s\n",
                            compiled->glsl_fragment_source.c_str());
            }
            if (!cross_target.empty() && spirv_compiled) {
                if (cross_target == "hlsl" || cross_target == "all") {
                    std::printf("\n--- HLSL SM6 Preview ---\n%s\n", multi.hlsl_preview.c_str());
                }
                if (cross_target == "msl" || cross_target == "all") {
                    std::printf("\n--- MSL 2.3 Preview ---\n%s\n", multi.msl_preview.c_str());
                }
                if (cross_target == "wgsl" || cross_target == "all") {
                    std::printf("\n--- WGSL Preview ---\n%s\n", multi.wgsl_preview.c_str());
                }
            }
        }

        pm.unload_all();
    }

    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after material-debug: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return exit_code;
}

void print_render_sequence_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s render-sequence <scene.stscene> --sequence <file.stseq> --out-dir <dir> [options]\n"
        "  --sequence <path>       Cinematic .stseq / .stseq.json sequence file (required)\n"
        "  --out-dir <dir>         Output directory for frame_000001.png..frame_NNNNNN.png (required)\n"
        "  --fps <N>               Frame rate (e.g. 24|30|60; default 24)\n"
        "  --start <S>             Start time in seconds (default 0)\n"
        "  --end <E>               End time in seconds (default sequence duration)\n"
        "  --max-frames <N>        Optional cap on exported frame count\n"
        "  --width <W>             Output width in pixels (default 1280)\n"
        "  --height <H>            Output height in pixels (default 720)\n"
        "  --backend <name>        auto|vulkan|opengl|software (default auto)\n"
        "  --gpu <sel>             Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --nextgen               Enable Next-Gen PBR + Bloom + SSAO + TAA rendering\n"
        "  --warmup <N>            Deterministic warmup frames at start time (default 2)\n"
        "  --manifest              Write per-frame hash manifest JSON (default enabled)\n"
        "  --no-manifest           Skip writing manifest.json\n"
        "  --sync-validation       Enable Vulkan Validation + Synchronization Validation\n"
        "  --seed <u64>            Deterministic RNG seed (default 0)\n"
        "  --plugin <path>         Load Stratum plugin shared library (repeatable)\n"
        "  --no-auto-plugins       Disable automatic sibling bundle plugin discovery\n"
        "  --json                  Print JSON export report to stdout\n"
        "  -h, --help              Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

int cmd_render_sequence(int argc, char** argv, const std::vector<std::filesystem::path>& global_plugins) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    stratum::runtime::SequenceExportConfig cfg{};
    cfg.plugin_paths = global_plugins;
    bool no_auto_plugins = false;
    bool json_out = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %.*s\n",
                             static_cast<int>(flag.size()), flag.data());
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_render_sequence_usage(stdout, argv0);
            return 0;
        } else if (arg == "--sequence") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.sequence_path = v;
        } else if (arg == "--out-dir") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.out_dir = v;
        } else if (arg == "--fps") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.fps) || cfg.fps == 0u || cfg.fps > 240u) {
                std::fprintf(stderr, "Invalid --fps value (expected 1..240)\n");
                return 2;
            }
        } else if (arg == "--start") {
            const char* v = need_val(arg);
            double sv = 0.0;
            if (!v || !parse_f64(v, sv) || sv < 0.0) {
                std::fprintf(stderr, "Invalid --start value\n");
                return 2;
            }
            cfg.start_sec = static_cast<float>(sv);
        } else if (arg == "--end") {
            const char* v = need_val(arg);
            double ev = 0.0;
            if (!v || !parse_f64(v, ev) || ev < 0.0) {
                std::fprintf(stderr, "Invalid --end value\n");
                return 2;
            }
            cfg.end_sec = static_cast<float>(ev);
        } else if (arg == "--max-frames") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.max_frames)) {
                std::fprintf(stderr, "Invalid --max-frames value\n");
                return 2;
            }
        } else if (arg == "--width") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.width) || cfg.width == 0u) {
                std::fprintf(stderr, "Invalid --width value\n");
                return 2;
            }
        } else if (arg == "--height") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.height) || cfg.height == 0u) {
                std::fprintf(stderr, "Invalid --height value\n");
                return 2;
            }
        } else if (arg == "--backend") {
            const char* v = need_val(arg);
            if (!v || !stratum::rhi::parse_rhi_backend(v, cfg.backend)) {
                std::fprintf(stderr, "Invalid --backend value (expected auto|vulkan|opengl|software)\n");
                return 2;
            }
        } else if (arg == "--gpu") {
            const char* v = need_val(arg);
            if (!v) return 2;
            auto parsed = stratum::rhi::parse_vk_device_selection(v);
            if (!parsed) {
                std::fprintf(stderr, "Invalid --gpu selector '%s': %s\n", v, parsed.error().message.c_str());
                return 2;
            }
            cfg.device_selection = *parsed;
        } else if (arg == "--nextgen") {
            cfg.nextgen = true;
        } else if (arg == "--warmup") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.warmup_frames)) {
                std::fprintf(stderr, "Invalid --warmup value\n");
                return 2;
            }
        } else if (arg == "--manifest") {
            cfg.write_manifest = true;
        } else if (arg == "--no-manifest") {
            cfg.write_manifest = false;
        } else if (arg == "--sync-validation") {
            cfg.enable_validation = true;
            cfg.require_validation = true;
            cfg.enable_sync_validation = true;
        } else if (arg == "--seed") {
            const char* v = need_val(arg);
            if (!v) return 2;
            char* endp = nullptr;
            const unsigned long long parsed = std::strtoull(v, &endp, 0);
            if (endp == v || *endp != '\0') {
                std::fprintf(stderr, "Invalid --seed value\n");
                return 2;
            }
            cfg.rng_seed = static_cast<uint64_t>(parsed);
        } else if (arg == "--plugin") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.plugin_paths.emplace_back(v);
        } else if (arg == "--no-auto-plugins") {
            no_auto_plugins = true;
        } else if (arg == "--json") {
            json_out = true;
        } else if (!arg.empty() && arg.front() == '-') {
            std::fprintf(stderr, "Unknown option for render-sequence: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_render_sequence_usage(stderr, argv0);
            return 2;
        } else if (cfg.scene_path.empty()) {
            cfg.scene_path = arg;
        } else {
            std::fprintf(stderr, "Unexpected positional argument for render-sequence: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    if (cfg.scene_path.empty() || cfg.sequence_path.empty() || cfg.out_dir.empty()) {
        std::fprintf(stderr, "render-sequence requires <scene.stscene>, --sequence <file.stseq>, and --out-dir <dir>\n");
        print_render_sequence_usage(stderr, argv0);
        return 2;
    }

    if (json_out) {
        stratum::set_log_stderr_only(true);
    }

    if (!no_auto_plugins) {
        cfg.plugin_paths = discover_bundle_plugins(cfg.scene_path, cfg.plugin_paths);
        if (cfg.plugin_paths.empty()) {
            cfg.plugin_paths = discover_soak_project_plugins(cfg.scene_path);
        }
    }

    auto res = stratum::runtime::export_sequence_frames(cfg);
    if (!res) {
        std::fprintf(stderr, "render-sequence failed: %s\n", res.error().message.c_str());
        return 1;
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after render-sequence: %llu bytes live\n",
                     static_cast<unsigned long long>(live_bytes));
        return 1;
    }

    if (json_out) {
        const std::string text = stratum::scene::dump_json(
            stratum::runtime::sequence_export_report_to_json(*res), 2);
        std::printf("%s\n", text.c_str());
    } else {
        std::printf("Rendered sequence '%s' on scene '%s' [%s %ux%u @%ufps]: %zu frames -> %s (combined_hash=0x%016llx)\n",
                    res->sequence_name.c_str(),
                    res->scene_name.c_str(),
                    res->backend_name.c_str(),
                    res->width,
                    res->height,
                    res->fps,
                    res->frames.size(),
                    res->out_dir.string().c_str(),
                    static_cast<unsigned long long>(res->combined_frames_hash));
    }
    return 0;
}

void print_recover_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s recover [scene.stscene] [options]\n"
        "  --scene <path>          Canonical .stscene file path (also accepts positional path)\n"
        "  --recovery-dir <dir>    Override recovery store directory (default: <scene_dir>/.stratum_recovery/<hash>/)\n"
        "  --status                Inspect recovery journal status without modifying disk (default)\n"
        "  --apply                 Apply recovered scene to canonical .stscene (refuses overwrite if disk diverged)\n"
        "  --merge                 3-way merge recovered scene with externally modified canonical .stscene\n"
        "  --force                 Force apply/merge even when canonical scene diverged or conflicts exist\n"
        "  --discard               Discard recovery journal, WAL, autosave, and stale crash sentinel\n"
        "  --json                  Emit pure structured JSON to stdout (redirects logs to stderr)\n"
        "  -h, --help              Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

int cmd_recover(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");

    bool json_out = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--json") {
            json_out = true;
            break;
        }
    }

    struct ScopedStderrGuard {
        bool prev = false;
        bool active = false;
        explicit ScopedStderrGuard(bool on)
            : prev(stratum::is_log_stderr_only()), active(on) {
            if (active) {
                stratum::set_log_stderr_only(true);
            }
        }
        ~ScopedStderrGuard() noexcept {
            if (active) {
                stratum::set_log_stderr_only(prev);
            }
        }
    } stderr_guard{json_out};

    std::filesystem::path scene_path;
    std::filesystem::path recovery_dir;
    bool flag_status = false;
    bool flag_apply = false;
    bool flag_merge = false;
    bool flag_discard = false;
    bool flag_force = false;

    auto emit_json_error = [&](std::string_view code,
                               std::string_view message,
                               const stratum::editor::RecoveryStatus* st = nullptr) {
        stratum::scene::JsonValue root = st
            ? stratum::editor::RecoveryJournal::status_to_json(*st)
            : stratum::scene::JsonValue::make_object();
        root.set("ok", false);
        root.set("code", code);
        root.set("error", message);
        if (!scene_path.empty() && !root.find("scene_path")) {
            root.set("scene_path", scene_path.string());
        }
        const std::string txt = stratum::scene::dump_json(root, 2);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        std::fputc('\n', stdout);
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view opt) -> const char* {
            if (i + 1 >= argc) {
                const std::string msg = "Missing value for " + std::string(opt);
                if (json_out) {
                    emit_json_error("invalid_argument", msg);
                } else {
                    std::fprintf(stderr, "%s\n", msg.c_str());
                }
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_recover_usage(stdout, argv0);
            return 0;
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            scene_path = v;
        } else if (arg == "--recovery-dir") {
            const char* v = need_val(arg);
            if (!v) return 2;
            recovery_dir = v;
        } else if (arg == "--status") {
            flag_status = true;
        } else if (arg == "--apply") {
            flag_apply = true;
        } else if (arg == "--merge") {
            flag_merge = true;
        } else if (arg == "--discard") {
            flag_discard = true;
        } else if (arg == "--force") {
            flag_force = true;
        } else if (arg == "--json") {
            json_out = true;
        } else if (!arg.empty() && arg.front() == '-') {
            const std::string msg = "Unknown option for recover: " + std::string(arg);
            if (json_out) {
                emit_json_error("invalid_argument", msg);
            } else {
                std::fprintf(stderr, "%s\n", msg.c_str());
                print_recover_usage(stderr, argv0);
            }
            return 2;
        } else if (scene_path.empty()) {
            scene_path = arg;
        } else {
            const std::string msg = "Unexpected positional argument for recover: " + std::string(arg);
            if (json_out) {
                emit_json_error("invalid_argument", msg);
            } else {
                std::fprintf(stderr, "%s\n", msg.c_str());
            }
            return 2;
        }
    }

    if (scene_path.empty()) {
        const std::string msg = "recover requires --scene <path> (or positional <scene.stscene>)";
        if (json_out) {
            emit_json_error("invalid_argument", msg);
        } else {
            std::fprintf(stderr, "%s\n", msg.c_str());
            print_recover_usage(stderr, argv0);
        }
        return 2;
    }

    const bool want_apply_or_merge = flag_apply || flag_merge;
    const int mode_count = (flag_status ? 1 : 0) + (want_apply_or_merge ? 1 : 0) + (flag_discard ? 1 : 0);
    if (mode_count > 1) {
        const std::string msg = "Conflicting recover actions: choose one of --status, --apply/--merge, or --discard";
        if (json_out) {
            emit_json_error("invalid_argument", msg);
        } else {
            std::fprintf(stderr, "%s\n", msg.c_str());
        }
        return 2;
    }
    if (!want_apply_or_merge && !flag_discard) {
        flag_status = true;
    }

    stratum::editor::RecoveryJournalOptions opts{};
    opts.scene_path = scene_path;
    opts.recovery_dir = recovery_dir;

    int rc = 0;
    {
        if (flag_status) {
            auto st = stratum::editor::RecoveryJournal::inspect(opts);
            if (!st) {
                if (json_out) {
                    emit_json_error("error", st.error().message);
                } else {
                    std::fprintf(stderr, "recover --status failed: %s\n", st.error().message.c_str());
                }
                rc = 1;
            } else if (json_out) {
                stratum::scene::JsonValue out = stratum::editor::RecoveryJournal::status_to_json(*st);
                out.set("ok", true);
                out.set("action", "status");
                const std::string txt = stratum::scene::dump_json(out, 2);
                std::fwrite(txt.data(), 1, txt.size(), stdout);
                std::fputc('\n', stdout);
            } else {
                std::printf("Recovery Status for %s\n"
                            "  recovery_dir:       %s\n"
                            "  live_peer_active:   %s\n"
                            "  unclean_shutdown:   %s\n"
                            "  recovery_available: %s\n"
                            "  wal_valid_records:  %llu (last_seq=%llu, truncated=%s, discarded=%lluB)\n"
                            "  autosave_valid:     %s (corrupt=%s)\n"
                            "  undo/redo depth:    %u / %u\n"
                            "  external_changed:   %s (merge_clean=%s, conflicts=%zu)\n",
                            st->scene_path.string().c_str(),
                            st->recovery_dir.string().c_str(),
                            st->live_peer_active ? "true" : "false",
                            st->unclean_shutdown ? "true" : "false",
                            st->recovery_available ? "true" : "false",
                            static_cast<unsigned long long>(st->wal_valid_records),
                            static_cast<unsigned long long>(st->wal_last_seq),
                            st->truncated_tail_detected ? "true" : "false",
                            static_cast<unsigned long long>(st->discarded_tail_bytes),
                            st->autosave_valid ? "true" : "false",
                            st->autosave_corrupt ? "true" : "false",
                            st->undo_depth,
                            st->redo_depth,
                            st->external_revision_changed ? "true" : "false",
                            st->merge_clean ? "true" : "false",
                            st->merge_conflicts.size());
            }
        } else if (flag_discard) {
            auto st = stratum::editor::RecoveryJournal::discard(opts);
            if (!st) {
                const std::string_view code = (st.error().code == stratum::ErrorCode::Conflict)
                    ? std::string_view("conflict")
                    : std::string_view("error");
                if (json_out) {
                    emit_json_error(code, st.error().message);
                } else {
                    std::fprintf(stderr, "recover --discard failed: %s\n", st.error().message.c_str());
                }
                rc = 1;
            } else if (json_out) {
                stratum::scene::JsonValue out = stratum::scene::JsonValue::make_object();
                out.set("ok", true);
                out.set("action", "discard");
                out.set("discarded", true);
                out.set("scene_path", scene_path.string());
                out.set("recovery_dir", stratum::editor::RecoveryJournal::resolve_recovery_dir(opts).string());
                const std::string txt = stratum::scene::dump_json(out, 2);
                std::fwrite(txt.data(), 1, txt.size(), stdout);
                std::fputc('\n', stdout);
            } else {
                std::printf("Discarded recovery store for %s\n", scene_path.string().c_str());
            }
        } else {
            // --apply or --merge
            stratum::editor::RecoveryApplyMode mode = stratum::editor::RecoveryApplyMode::Strict;
            if (flag_merge) {
                mode = flag_force ? stratum::editor::RecoveryApplyMode::ForceMerge
                                  : stratum::editor::RecoveryApplyMode::Merge;
            } else if (flag_force) {
                mode = stratum::editor::RecoveryApplyMode::ForceLocal;
            }

            auto pre_status = stratum::editor::RecoveryJournal::inspect(opts);
            auto res = stratum::editor::RecoveryJournal::recover_to_disk(opts, mode);
            if (!res) {
                std::string_view code = "error";
                if (res.error().code == stratum::ErrorCode::Conflict) {
                    code = "conflict";
                } else if (res.error().code == stratum::ErrorCode::NotFound) {
                    code = "not_found";
                }
                if (json_out) {
                    emit_json_error(code, res.error().message, pre_status ? &(*pre_status) : nullptr);
                } else {
                    std::fprintf(stderr, "recover failed: %s\n", res.error().message.c_str());
                }
                rc = 1;
            } else if (json_out) {
                stratum::scene::JsonValue out = stratum::editor::RecoveryJournal::status_to_json(res->status);
                out.set("ok", true);
                out.set("action", flag_merge ? "merge" : "apply");
                out.set("applied", true);
                out.set("merged", res->merged);
                out.set("wrote_disk", res->wrote_disk);
                out.set("new_revision", res->new_revision.token);
                out.set("restored_undo_depth", res->restored_undo_depth);
                out.set("restored_redo_depth", res->restored_redo_depth);
                const std::string txt = stratum::scene::dump_json(out, 2);
                std::fwrite(txt.data(), 1, txt.size(), stdout);
                std::fputc('\n', stdout);
            } else {
                std::printf("Recovered %s (%s) -> new_revision=%s (undo=%u redo=%u)\n",
                            scene_path.string().c_str(),
                            res->merged ? "3-way merged" : "applied",
                            res->new_revision.token.c_str(),
                            res->restored_undo_depth,
                            res->restored_redo_depth);
            }
        }
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after recover: %llu bytes live\n",
                     static_cast<unsigned long long>(live_bytes));
        return 1;
    }
    return rc;
}

int cmd_vfx_inspect(int argc, char** argv) {
    using stratum::scene::JsonValue;
    bool json_mode = false;
    bool hot_reload_check = false;
    std::string asset_path_str;
    uint32_t sim_ticks = 0u;
    double dt_sec = 1.0 / 60.0;
    bool has_ground_y = false;
    double ground_y = 0.0;

    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--json") {
            json_mode = true;
        }
    }
    if (json_mode) {
        stratum::core::set_log_stderr_only(true);
    }

    auto fail_vfx = [&](std::string_view code, std::string_view message) -> int {
        if (json_mode) {
            JsonValue err = JsonValue::make_object();
            err.set("ok", false);
            err.set("command", "vfx-inspect");
            err.set("asset", asset_path_str);
            err.set("error_code", std::string(code));
            err.set("error", std::string(message));
            std::puts(stratum::scene::dump_json(err, 2).c_str());
            std::fflush(stdout);
        } else {
            std::fprintf(stderr, "vfx-inspect error (%.*s): %.*s\n",
                         static_cast<int>(code.size()), code.data(),
                         static_cast<int>(message.size()), message.data());
        }
        return 1;
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--json") {
            continue;
        } else if (a == "--hot-reload-check") {
            hot_reload_check = true;
        } else if (a == "--asset" && i + 1 < argc) {
            asset_path_str = argv[++i];
        } else if (a == "--simulate-ticks" && i + 1 < argc) {
            const std::string_view tv = argv[++i];
            uint32_t n = 0u;
            const auto [p, ec] = std::from_chars(tv.data(), tv.data() + tv.size(), n);
            if (ec != std::errc{} || p != tv.data() + tv.size() || n > stratum::particles::kMaxVfxSimTicksPerCall) {
                return fail_vfx("invalid_argument", "Invalid --simulate-ticks (expected 0..10000)");
            }
            sim_ticks = n;
        } else if (a == "--dt" && i + 1 < argc) {
            const std::string_view dv = argv[++i];
            double v = 0.0;
            const auto [p, ec] = stratum::core::from_chars_fp(dv.data(), dv.data() + dv.size(), v);
            if (ec != std::errc{} || p != dv.data() + dv.size() || !std::isfinite(v) || v <= 0.0 || v > 1.0) {
                return fail_vfx("invalid_argument", "Invalid --dt (expected finite in (0, 1])");
            }
            dt_sec = v;
        } else if (a == "--ground-y" && i + 1 < argc) {
            const std::string_view gv = argv[++i];
            double v = 0.0;
            const auto [p, ec] = stratum::core::from_chars_fp(gv.data(), gv.data() + gv.size(), v);
            if (ec != std::errc{} || p != gv.data() + gv.size() || !std::isfinite(v) || std::abs(v) > 1.0e5) {
                return fail_vfx("invalid_argument", "Invalid --ground-y (expected finite in [-1e5, 1e5])");
            }
            has_ground_y = true;
            ground_y = v;
        } else if (a == "--help" || a == "-h") {
            std::fprintf(stdout,
                "Usage: %s vfx-inspect --asset <file.stvfx> [--simulate-ticks N] [--dt <sec>] [--ground-y <y>] [--hot-reload-check] [--json]\n",
                argc > 0 ? "stratum" : "stratum");
            return 0;
        } else {
            return fail_vfx("invalid_argument", "Unknown vfx-inspect option: " + std::string(a));
        }
    }

    if (asset_path_str.empty()) {
        return fail_vfx("invalid_argument", "Missing required --asset <file.stvfx>");
    }

    const std::filesystem::path asset_path(asset_path_str);
    auto loaded = stratum::particles::load_stvfx_file(asset_path);
    if (!loaded) {
        return fail_vfx(stratum::to_string(loaded.error().code), loaded.error().message);
    }

    stratum::particles::VfxAsset asset = std::move(*loaded);
    if (has_ground_y) {
        for (auto& st : asset.stages) {
            if (st.collision.collide_ground_plane) {
                st.collision.ground_plane_y = static_cast<float>(ground_y);
            }
        }
    }

    const std::vector<std::string> deps = stratum::particles::collect_vfx_asset_dependencies(asset);
    const std::string canonical_json = stratum::particles::serialize_stvfx_json(asset, false);
    stratum::particles::VfxGraphInstance graph;
    if (auto st = graph.init(asset); !st) {
        return fail_vfx(stratum::to_string(st.error().code), st.error().message);
    }
    graph.set_origin(stratum::Vec3(0.0f, 1.5f, 0.0f));
    for (uint32_t t = 0u; t < sim_ticks; ++t) {
        graph.step(static_cast<float>(dt_sec));
    }

    bool reload_valid_ok = true;
    bool reload_fallback_ok = true;
    std::string reload_fallback_err;
    if (hot_reload_check) {
        const uint64_t hash_before = graph.compute_state_hash();
        std::string err;
        reload_valid_ok = graph.reload_from_json(canonical_json, &err).has_value();
        const std::string corrupt = R"({"schema_version":1,"name":"bad","unknown_key":1,"stages":[]})";
        const auto bad_res = graph.reload_from_json(corrupt, &reload_fallback_err);
        reload_fallback_ok = (!bad_res.has_value() && graph.compute_state_hash() == hash_before);
        if (!reload_valid_ok || !reload_fallback_ok) {
            return fail_vfx("hot_reload_failed", "Hot-reload or fallback invariant failed");
        }
    }

    const auto st = graph.stats();
    const uint64_t state_hash = graph.compute_state_hash();
    graph.clear();
    const size_t live_bytes = stratum::MemoryTracker::total_live_bytes();

    if (json_mode) {
        JsonValue out = JsonValue::make_object();
        out.set("ok", true);
        out.set("command", "vfx-inspect");
        out.set("asset", asset_path_str);
        out.set("name", asset.name);
        out.set("schema_version", asset.schema_version);
        out.set("seed", asset.seed);
        out.set("looping", asset.looping);
        out.set("max_total_particles", asset.max_total_particles);
        out.set("max_sub_emitter_depth", asset.max_sub_emitter_depth);
        out.set("stage_count", st.stage_count);
        out.set("simulated_ticks", sim_ticks);
        out.set("dt", dt_sec);
        out.set("total_alive", st.total_alive);
        out.set("billboard_alive", st.billboard_alive);
        out.set("mesh_alive", st.mesh_alive);
        out.set("active_ribbons", st.active_ribbons);
        out.set("ribbon_verts", st.ribbon_verts);
        out.set("total_spawned", st.total_spawned);
        out.set("collision_events", st.collision_events);
        out.set("sub_emitter_events", st.sub_emitter_events);
        out.set("state_hash", std::format("0x{:016x}", state_hash));
        out.set("hot_reload_checked", hot_reload_check);
        if (hot_reload_check) {
            out.set("hot_reload_valid_ok", reload_valid_ok);
            out.set("hot_reload_fallback_ok", reload_fallback_ok);
            out.set("hot_reload_fallback_error", reload_fallback_err);
        }
        JsonValue dep_arr = JsonValue::make_array();
        for (const std::string& d : deps) dep_arr.array_val.push_back(JsonValue(d));
        out.set("dependencies", std::move(dep_arr));
        JsonValue stages_arr = JsonValue::make_array();
        for (const auto& s : asset.stages) {
            JsonValue sj = JsonValue::make_object();
            sj.set("name", s.name);
            sj.set("render_mode", std::string(stratum::particles::vfx_render_mode_to_string(s.render_mode)));
            sj.set("shape", std::string(stratum::particles::vfx_shape_to_string(s.shape)));
            sj.set("max_particles", s.max_particles);
            sj.set("spawn_rate", static_cast<double>(s.spawn_rate));
            sj.set("curl_strength", static_cast<double>(s.force_field.curl_strength));
            sj.set("soft_fade_dist", static_cast<double>(s.soft_fade_dist));
            sj.set("collision_enabled", s.collision.enabled);
            sj.set("sub_emitter_count", static_cast<uint64_t>(s.sub_emitters.size()));
            stages_arr.array_val.push_back(std::move(sj));
        }
        out.set("stages", std::move(stages_arr));
        out.set("live_bytes", static_cast<uint64_t>(live_bytes));
        std::puts(stratum::scene::dump_json(out, 2).c_str());
        std::fflush(stdout);
    } else {
        std::fprintf(stdout,
            "vfx-inspect: %s (v%u, stages=%u, ticks=%u, alive=%u, col=%llu, sub=%llu, rib_verts=%u, mesh=%u, hash=0x%016llx)\n",
            asset.name.c_str(), asset.schema_version, st.stage_count, sim_ticks,
            st.total_alive,
            static_cast<unsigned long long>(st.collision_events),
            static_cast<unsigned long long>(st.sub_emitter_events),
            st.ribbon_verts, st.mesh_alive,
            static_cast<unsigned long long>(state_hash));
    }
    return 0;
}

int cmd_debug_trace(int argc, char** argv) {
    using stratum::scene::JsonValue;
    bool json_mode = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--json") {
            json_mode = true;
            break;
        }
    }

    struct DebugTraceLogGuard {
        bool active = false;
        explicit DebugTraceLogGuard(bool on) : active(on) {
            if (active) stratum::core::set_log_stderr_only(true);
        }
        ~DebugTraceLogGuard() {
            if (active) stratum::core::set_log_stderr_only(false);
        }
    } log_guard(json_mode);

    std::string trace_path_str;
    std::string baseline_path_str;
    std::string entity_filter;
    std::optional<stratum::runtime::GameplayEventCategory> category_filter;
    std::optional<uint64_t> from_tick;
    std::optional<uint64_t> to_tick;
    std::string state_tag_filter;
    bool do_diff = false;
    bool do_why_failed = false;
    std::string export_repro_dir;
    std::string bundle_name = "repro_bundle";
    std::string scene_path_str;
    std::string replay_path_str;
    uint32_t max_results = 256u;

    auto fail_dbg = [&](std::string_view code, std::string_view message) -> int {
        if (json_mode) {
            JsonValue err = JsonValue::make_object();
            err.set("ok", false);
            err.set("command", "debug-trace");
            err.set("trace", trace_path_str);
            err.set("error_code", std::string(code));
            err.set("error", std::string(message));
            std::puts(stratum::scene::dump_json(err, 2).c_str());
            std::fflush(stdout);
        } else {
            std::fprintf(stderr, "debug-trace error (%.*s): %.*s\n",
                         static_cast<int>(code.size()), code.data(),
                         static_cast<int>(message.size()), message.data());
        }
        return 1;
    };

    auto parse_u64_arg = [](std::string_view sv, uint64_t& out) -> bool {
        if (sv.empty()) return false;
        uint64_t v = 0ULL;
        const auto [p, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
        if (ec != std::errc{} || p != sv.data() + sv.size()) return false;
        out = v;
        return true;
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--json") {
            continue;
        } else if (a == "--help" || a == "-h") {
            std::fprintf(stdout,
                "Usage: stratum debug-trace --trace <a.sttrace> [options]\n"
                "  --trace <path>          Actual .sttrace file (required)\n"
                "  --baseline <path>       Expected baseline .sttrace file\n"
                "  --entity <name>         Filter timeline / trace specific entity\n"
                "  --category <cat>        Filter by GameplayEventCategory\n"
                "  --from-tick <N>         Inclusive start tick\n"
                "  --to-tick <N>           Inclusive end tick\n"
                "  --tag <substr>          Filter by state_tag/detail substring\n"
                "  --max-results <N>       Maximum returned events/samples in [1, 4096] (default 256)\n"
                "  --diff                  Diff --baseline vs --trace\n"
                "  --why-failed            Run backward root-cause failure analysis\n"
                "  --export-repro <dir>    Export minimal deterministic zero-host-path repro bundle\n"
                "  --bundle-name <name>    Optional bundle identifier (default repro_bundle)\n"
                "  --scene <path>          Optional .stscene to include in repro bundle\n"
                "  --replay <path>         Optional .streplay/.strep to include in repro bundle\n"
                "  --json                  Emit pure JSON on stdout (logs diverted to stderr)\n");
            return 0;
        } else if (a == "--trace" && i + 1 < argc) {
            trace_path_str = argv[++i];
            if (trace_path_str.empty()) return fail_dbg("invalid_argument", "--trace requires a non-empty path");
        } else if (a == "--baseline" && i + 1 < argc) {
            baseline_path_str = argv[++i];
            if (baseline_path_str.empty()) return fail_dbg("invalid_argument", "--baseline requires a non-empty path");
        } else if (a == "--entity" && i + 1 < argc) {
            entity_filter = argv[++i];
            if (entity_filter.empty()) return fail_dbg("invalid_argument", "--entity requires a non-empty name");
        } else if (a == "--category" && i + 1 < argc) {
            const std::string_view cs = argv[++i];
            auto cat = stratum::runtime::parse_gameplay_event_category(cs);
            if (!cat.has_value()) {
                return fail_dbg("invalid_argument", "Unknown --category: " + std::string(cs));
            }
            category_filter = *cat;
        } else if (a == "--from-tick" && i + 1 < argc) {
            uint64_t v = 0ULL;
            if (!parse_u64_arg(argv[++i], v)) {
                return fail_dbg("invalid_argument", "Invalid --from-tick (expected uint64)");
            }
            from_tick = v;
        } else if (a == "--to-tick" && i + 1 < argc) {
            uint64_t v = 0ULL;
            if (!parse_u64_arg(argv[++i], v)) {
                return fail_dbg("invalid_argument", "Invalid --to-tick (expected uint64)");
            }
            to_tick = v;
        } else if (a == "--tag" && i + 1 < argc) {
            state_tag_filter = argv[++i];
            if (state_tag_filter.empty()) return fail_dbg("invalid_argument", "--tag requires a non-empty value");
        } else if (a == "--max-results" && i + 1 < argc) {
            uint64_t v = 0ULL;
            if (!parse_u64_arg(argv[++i], v) || v == 0ULL || v > 4096ULL) {
                return fail_dbg("invalid_argument", "Invalid --max-results (expected integer in [1, 4096])");
            }
            max_results = static_cast<uint32_t>(v);
        } else if (a == "--diff") {
            do_diff = true;
        } else if (a == "--why-failed") {
            do_why_failed = true;
        } else if (a == "--export-repro" && i + 1 < argc) {
            export_repro_dir = argv[++i];
            if (export_repro_dir.empty()) return fail_dbg("invalid_argument", "--export-repro requires a non-empty directory");
        } else if (a == "--bundle-name" && i + 1 < argc) {
            bundle_name = argv[++i];
            if (bundle_name.empty()) return fail_dbg("invalid_argument", "--bundle-name requires a non-empty name");
        } else if (a == "--scene" && i + 1 < argc) {
            scene_path_str = argv[++i];
            if (scene_path_str.empty()) return fail_dbg("invalid_argument", "--scene requires a non-empty path");
        } else if (a == "--replay" && i + 1 < argc) {
            replay_path_str = argv[++i];
            if (replay_path_str.empty()) return fail_dbg("invalid_argument", "--replay requires a non-empty path");
        } else {
            return fail_dbg("invalid_argument", "Unknown or incomplete debug-trace option: " + std::string(a));
        }
    }

    if (trace_path_str.empty()) {
        return fail_dbg("invalid_argument", "Missing required --trace <file.sttrace>");
    }
    if (from_tick.has_value() && to_tick.has_value() && *from_tick > *to_tick) {
        return fail_dbg("invalid_argument", "--from-tick must be <= --to-tick");
    }
    if (do_diff && baseline_path_str.empty()) {
        return fail_dbg("invalid_argument", "--diff requires --baseline <expected.sttrace>");
    }

    JsonValue out = JsonValue::make_object();
    std::string human_summary;
    {
        auto actual_res = stratum::runtime::load_gameplay_trace_file(std::filesystem::path(trace_path_str));
        if (!actual_res) {
            return fail_dbg(stratum::to_string(actual_res.error().code), actual_res.error().message);
        }
        const stratum::runtime::GameplayTrace& actual = *actual_res;

        std::optional<stratum::runtime::GameplayTrace> baseline_opt;
        if (!baseline_path_str.empty()) {
            auto base_res = stratum::runtime::load_gameplay_trace_file(std::filesystem::path(baseline_path_str));
            if (!base_res) {
                return fail_dbg(stratum::to_string(base_res.error().code), base_res.error().message);
            }
            baseline_opt = std::move(*base_res);
        }

        out.set("ok", true);
        out.set("command", "debug-trace");
        out.set("trace", trace_path_str);
        if (!baseline_path_str.empty()) {
            out.set("baseline", baseline_path_str);
        }
        out.set("metadata", stratum::runtime::gameplay_trace_metadata_to_json(actual.meta));

        // Timeline query
        stratum::runtime::TimelineQuery tq{};
        tq.from_tick = from_tick;
        tq.to_tick = to_tick;
        tq.category = category_filter;
        tq.entity_name = entity_filter;
        tq.state_tag_contains = state_tag_filter;
        tq.max_results = max_results;
        auto tq_res = stratum::runtime::query_timeline(actual, tq);
        if (!tq_res) {
            return fail_dbg(stratum::to_string(tq_res.error().code), tq_res.error().message);
        }
        out.set("timeline", stratum::runtime::timeline_query_result_to_json(*tq_res));

        // Entity trace when --entity specified
        if (!entity_filter.empty()) {
            stratum::runtime::EntityTraceQuery eq{};
            eq.entity_name = entity_filter;
            eq.from_tick = from_tick;
            eq.to_tick = to_tick;
            eq.category = category_filter;
            eq.max_results = max_results;
            auto eq_res = stratum::runtime::query_entity_trace(actual, eq);
            if (!eq_res) {
                return fail_dbg(stratum::to_string(eq_res.error().code), eq_res.error().message);
            }
            out.set("entity_trace", stratum::runtime::entity_trace_result_to_json(*eq_res));
        }

        std::optional<stratum::runtime::TraceDivergenceDiff> diff_opt;
        if (do_diff && baseline_opt.has_value()) {
            diff_opt = stratum::runtime::diff_gameplay_traces(*baseline_opt, actual);
            out.set("diff", stratum::runtime::trace_divergence_diff_to_json(*diff_opt));
        }

        std::optional<stratum::runtime::CausalAnalysisResult> why_opt;
        if (do_why_failed) {
            stratum::runtime::WhyFailedQuery wq{};
            wq.target_entity = entity_filter;
            wq.failure_tag = state_tag_filter;
            why_opt = stratum::runtime::analyze_why_failed(
                actual, baseline_opt ? &(*baseline_opt) : nullptr, wq);
            out.set("why_failed", stratum::runtime::causal_analysis_to_json(*why_opt));
        }

        if (!export_repro_dir.empty()) {
            stratum::runtime::ReproBundleRequest breq{};
            breq.out_dir = std::filesystem::path(export_repro_dir);
            breq.bundle_name = bundle_name;
            breq.actual_trace = &actual;
            breq.expected_trace = baseline_opt ? &(*baseline_opt) : nullptr;
            breq.diff = diff_opt ? &(*diff_opt) : nullptr;
            breq.analysis = why_opt ? &(*why_opt) : nullptr;
            breq.analysis_query.target_entity = entity_filter;
            breq.analysis_query.failure_tag = state_tag_filter;
            if (!scene_path_str.empty()) breq.scene_file_path = std::filesystem::path(scene_path_str);
            if (!replay_path_str.empty()) breq.replay_file_path = std::filesystem::path(replay_path_str);

            auto bres = stratum::runtime::export_repro_bundle(breq);
            if (!bres) {
                return fail_dbg(stratum::to_string(bres.error().code), bres.error().message);
            }
            JsonValue bj = JsonValue::make_object();
            bj.set("out_dir", export_repro_dir);
            bj.set("manifest_path", bres->manifest_path.string());
            bj.set("total_bytes_written", bres->total_bytes_written);
            bj.set("actual_final_state_hash", std::format("0x{:016x}", bres->actual_final_state_hash));
            if (bres->first_divergent_tick.has_value()) {
                bj.set("first_divergent_tick", *bres->first_divergent_tick);
            } else {
                bj.set("first_divergent_tick", JsonValue::make_null());
            }
            bj.set("top_root_cause", bres->top_root_cause_summary);
            JsonValue rfiles = JsonValue::make_array();
            for (const std::string& rf : bres->relative_files) rfiles.push_back(rf);
            bj.set("relative_files", std::move(rfiles));
            out.set("repro_bundle", std::move(bj));
        }

        human_summary = std::format(
            "debug-trace: session='{}' ticks={} events={} checkpoints={} outcome='{}'",
            actual.meta.session_name,
            actual.meta.total_ticks,
            tq_res->total_matching_events,
            tq_res->total_matching_checkpoints,
            actual.meta.outcome_tag);
        if (diff_opt.has_value()) {
            human_summary += "\n  diff: " + diff_opt->summary;
        }
        if (why_opt.has_value()) {
            human_summary += "\n  why_failed: " + why_opt->failure_summary;
            if (!why_opt->hypotheses.empty()) {
                human_summary += "\n  top_cause: " + why_opt->hypotheses.front().summary;
            }
        }
        if (!export_repro_dir.empty()) {
            human_summary += "\n  repro_bundle: " + export_repro_dir;
        }
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    out.set("live_bytes", live_bytes);
    if (json_mode) {
        std::puts(stratum::scene::dump_json(out, 2).c_str());
        std::fflush(stdout);
    } else {
        std::fprintf(stdout, "%s\n", human_summary.c_str());
    }
    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after debug-trace: %llu bytes live\n",
                     static_cast<unsigned long long>(live_bytes));
        return 1;
    }
    return 0;
}

int cmd_pcg_generate(int argc, char** argv) {
    bool json_out = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--json") {
            json_out = true;
            break;
        }
    }

    struct PcgLogStderrGuard {
        bool prev = false;
        bool active = false;
        explicit PcgLogStderrGuard(bool on) : prev(stratum::is_log_stderr_only()), active(on) {
            if (active) stratum::set_log_stderr_only(true);
        }
        ~PcgLogStderrGuard() noexcept {
            if (active) stratum::set_log_stderr_only(prev);
        }
    } log_guard{json_out};

    auto emit_json_error = [&](std::string_view code, std::string_view msg) {
        stratum::scene::JsonValue err = stratum::scene::JsonValue::make_object();
        err.set("ok", false);
        err.set("command", "pcg-generate");
        err.set("error_code", std::string(code));
        err.set("error", std::string(msg));
        err.set("live_bytes", stratum::MemoryTracker::total_live_bytes());
        const std::string txt = stratum::scene::dump_json(err, 2);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    };

    auto fail_cmd = [&](std::string_view code, std::string_view msg) -> int {
        if (json_out) {
            emit_json_error(code, msg);
        } else {
            std::fprintf(stderr, "pcg-generate error (%.*s): %.*s\n",
                         static_cast<int>(code.size()), code.data(),
                         static_cast<int>(msg.size()), msg.data());
        }
        return 1;
    };

    std::filesystem::path spec_path;
    std::string preset_name;
    std::optional<uint64_t> seed_override;
    std::optional<float> size_override;
    std::optional<uint32_t> res_override;
    std::optional<uint32_t> cells_override;
    std::filesystem::path out_dir;
    bool bake_cells = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "-h" || a == "--help") {
            std::fprintf(stdout,
                "Usage: %s pcg-generate [options]\n"
                "  --spec <file.stpcg>      Load declarative .stpcg specification\n"
                "  --preset <4x4km|demo>    Use built-in multi-biome preset (default: demo)\n"
                "  --seed <u64>             Override deterministic RNG seed\n"
                "  --size-m <float>         Override square world size in meters\n"
                "  --resolution <N>         Override terrain grid resolution (17..2049)\n"
                "  --cells <N>              Override streaming partition NxN cell count (1..32)\n"
                "  --out <dir>              Output directory for baked/exported files\n"
                "  --bake-cells             Bake World Partition streaming cells (.stworld/.stpartition/.stscene/.stheight/.stfoliage)\n"
                "  --json                   Emit pure structured JSON to stdout\n",
                argv[0]);
            return 0;
        }
        if (a == "--json") {
            continue;
        }
        if (a == "--bake-cells") {
            bake_cells = true;
            continue;
        }
        auto need_val = [&](std::string_view flag) -> std::optional<std::string_view> {
            if (i + 1 >= argc) return std::nullopt;
            ++i;
            (void)flag;
            return std::string_view(argv[i]);
        };
        if (a == "--spec") {
            auto v = need_val(a);
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing path for --spec");
            spec_path = std::filesystem::path(*v);
        } else if (a == "--preset") {
            auto v = need_val(a);
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing name for --preset");
            preset_name = std::string(*v);
        } else if (a == "--seed") {
            auto v = need_val(a);
            if (!v || v->empty() || (*v)[0] == '-') return fail_cmd("invalid_argument", "Invalid --seed (expected unsigned 64-bit integer)");
            uint64_t parsed = 0ULL;
            const auto r = std::from_chars(v->data(), v->data() + v->size(), parsed, 10);
            if (r.ec != std::errc{} || r.ptr != v->data() + v->size()) {
                return fail_cmd("invalid_argument", "Invalid --seed value: " + std::string(*v));
            }
            seed_override = parsed;
        } else if (a == "--size-m") {
            auto v = need_val(a);
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --size-m");
            double parsed = 0.0;
            const auto r = stratum::core::from_chars_fp(v->data(), v->data() + v->size(), parsed);
            if (r.ec != std::errc{} || r.ptr != v->data() + v->size() ||
                !std::isfinite(parsed) || parsed <= 0.0 ||
                parsed > static_cast<double>(std::numeric_limits<float>::max())) {
                return fail_cmd("invalid_argument", "Invalid --size-m value: " + std::string(*v));
            }
            size_override = static_cast<float>(parsed);
        } else if (a == "--resolution") {
            auto v = need_val(a);
            if (!v || v->empty() || (*v)[0] == '-') return fail_cmd("invalid_argument", "Invalid --resolution");
            uint32_t parsed = 0u;
            const auto r = std::from_chars(v->data(), v->data() + v->size(), parsed, 10);
            if (r.ec != std::errc{} || r.ptr != v->data() + v->size()) {
                return fail_cmd("invalid_argument", "Invalid --resolution value: " + std::string(*v));
            }
            res_override = parsed;
        } else if (a == "--cells") {
            auto v = need_val(a);
            if (!v || v->empty() || (*v)[0] == '-') return fail_cmd("invalid_argument", "Invalid --cells");
            uint32_t parsed = 0u;
            const auto r = std::from_chars(v->data(), v->data() + v->size(), parsed, 10);
            if (r.ec != std::errc{} || r.ptr != v->data() + v->size()) {
                return fail_cmd("invalid_argument", "Invalid --cells value: " + std::string(*v));
            }
            cells_override = parsed;
        } else if (a == "--out") {
            auto v = need_val(a);
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing directory for --out");
            out_dir = std::filesystem::path(*v);
        } else {
            return fail_cmd("invalid_argument", "Unknown pcg-generate option: " + std::string(a));
        }
    }

    if (bake_cells && out_dir.empty()) {
        return fail_cmd("invalid_argument", "--bake-cells requires --out <dir>");
    }

    stratum::scene::JsonValue summary_json = stratum::scene::JsonValue::make_object();
    std::string human_summary;
    std::string err_code_out;
    std::string err_msg_out;
    int rc = 0;

    {
        stratum::world::PcgEnvironmentSpec spec{};
        const bool from_spec_file = !spec_path.empty();
        if (from_spec_file) {
            if (!preset_name.empty()) {
                err_code_out = "invalid_argument";
                err_msg_out = "Cannot combine --spec with --preset";
                rc = 1;
            } else {
                auto loaded = stratum::world::load_stpcg(spec_path);
                if (!loaded) {
                    err_code_out = "parse_error";
                    err_msg_out = loaded.error().message;
                    rc = 1;
                } else {
                    spec = std::move(*loaded);
                }
            }
        } else {
            if (preset_name.empty()) preset_name = "demo";
            if (preset_name == "4x4km") {
                spec = stratum::world::make_pcg_preset_4x4km(seed_override.value_or(42015ULL));
            } else if (preset_name == "demo") {
                spec = stratum::world::make_pcg_preset_demo(seed_override.value_or(42015ULL));
            } else {
                err_code_out = "invalid_argument";
                err_msg_out = "Unknown --preset '" + preset_name + "' (expected '4x4km' or 'demo')";
                rc = 1;
            }
        }

        if (rc == 0) {
            if (seed_override) spec.seed = *seed_override;
            if (res_override) spec.resolution = *res_override;
            if (cells_override) {
                spec.partition.cells_x = *cells_override;
                spec.partition.cells_z = *cells_override;
            }
            if (size_override) {
                const float old_size = spec.world_size_m;
                const float new_size = *size_override;
                spec.world_size_m = new_size;
                if (!from_spec_file && old_size > 1e-3f && new_size >= stratum::world::kMinPcgWorldSizeM &&
                    new_size <= stratum::world::kMaxPcgWorldSizeM) {
                    const float ratio = new_size / old_size;
                    spec.macro.base_frequency = std::clamp(spec.macro.base_frequency / ratio, 1e-5f, 9.0f);
                    spec.macro.temperature_scale = std::clamp(spec.macro.temperature_scale / ratio, 1e-5f, 9.0f);
                    spec.macro.moisture_scale = std::clamp(spec.macro.moisture_scale / ratio, 1e-5f, 9.0f);
                    spec.macro.warp_strength_m = std::clamp(spec.macro.warp_strength_m * ratio, 0.0f, new_size * 0.25f);
                    for (auto& sp : spec.splines) {
                        for (auto& cp : sp.control_points_xz) {
                            cp.x *= ratio;
                            cp.y *= ratio;
                        }
                        sp.half_width_m = std::clamp(sp.half_width_m * ratio, 0.5f, new_size * 0.20f);
                        sp.blend_width_m = std::clamp(sp.blend_width_m * ratio, 0.5f, new_size * 0.20f);
                        sp.exclusion_margin_m = std::clamp(sp.exclusion_margin_m * ratio, 0.25f, new_size * 0.20f);
                        sp.lantern_spacing_m = std::max(2.0f, sp.lantern_spacing_m * ratio);
                    }
                    const float new_half = new_size * 0.5f;
                    for (auto& st : spec.settlements) {
                        st.radius_m = std::clamp(st.radius_m * ratio, 5.0f, new_size * 0.30f);
                        const float max_c = std::max(0.0f, new_half - st.radius_m - 0.5f);
                        st.center_xz.x = std::clamp(st.center_xz.x * ratio, -max_c, max_c);
                        st.center_xz.y = std::clamp(st.center_xz.y * ratio, -max_c, max_c);
                        st.blend_margin_m = std::clamp(st.blend_margin_m * ratio, 1.0f, new_size * 0.30f);
                        st.exclusion_margin_m = std::clamp(st.exclusion_margin_m * ratio, 0.25f, new_size * 0.20f);
                        st.plaza_radius_m = std::min(st.plaza_radius_m * ratio, st.radius_m * 0.45f);
                        st.ring_road_width_m = std::min(st.ring_road_width_m * ratio, (st.radius_m - st.plaza_radius_m) * 0.45f);
                    }
                    for (auto& r : spec.scatter_rules) {
                        r.min_spacing_m = std::clamp(r.min_spacing_m * ratio, 0.5f, new_size * 0.5f);
                        if (r.density_noise_freq > 0.0f) {
                            r.density_noise_freq = std::clamp(r.density_noise_freq / ratio, 1e-5f, 9.0f);
                        }
                    }
                    spec.partition.load_radius_m = std::max(8.0f, spec.partition.load_radius_m * ratio);
                    spec.partition.unload_radius_m = std::max(spec.partition.load_radius_m, spec.partition.unload_radius_m * ratio);
                    spec.partition.hlod_radius_m = (spec.partition.hlod_radius_m > 0.0f)
                        ? std::max(spec.partition.unload_radius_m, spec.partition.hlod_radius_m * ratio)
                        : 0.0f;
                }
            }

            auto gen_res = stratum::world::generate_pcg_environment(spec);
            if (!gen_res) {
                err_code_out = "validation_error";
                err_msg_out = gen_res.error().message;
                rc = 1;
            } else {
                const stratum::world::PcgEnvironmentResult& env = *gen_res;
                std::optional<stratum::world::PcgBakeResult> bake_opt;
                if (bake_cells) {
                    auto bres = stratum::world::bake_pcg_streaming_cells(env, out_dir);
                    if (!bres) {
                        err_code_out = "io_error";
                        err_msg_out = bres.error().message;
                        rc = 1;
                    } else {
                        bake_opt = std::move(*bres);
                    }
                } else if (!out_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::create_directories(out_dir, ec);
                    if (ec) {
                        err_code_out = "io_error";
                        err_msg_out = "Failed to create output dir: " + ec.message();
                        rc = 1;
                    } else {
                        if (auto st = stratum::world::save_stpcg(out_dir / "world.stpcg", env.spec); !st) {
                            err_code_out = "io_error";
                            err_msg_out = st.error().message;
                            rc = 1;
                        } else if (auto hst = env.terrain->save_stheight(out_dir / "terrain.stheight"); !hst) {
                            err_code_out = "io_error";
                            err_msg_out = hst.error().message;
                            rc = 1;
                        } else if (env.foliage) {
                            if (auto fst = env.foliage->save_stfoliage(out_dir / "foliage.stfoliage"); !fst) {
                                err_code_out = "io_error";
                                err_msg_out = fst.error().message;
                                rc = 1;
                            }
                        }
                    }
                }

                if (rc == 0) {
                    summary_json = stratum::world::pcg_result_to_summary_json(
                        env, bake_opt ? &(*bake_opt) : nullptr, preset_name);
                    summary_json.set("command", "pcg-generate");
                    human_summary = std::format(
                        "PCG '{}' seed={} size={:.0f}m res={}x{} biomes={} road={:.1f}m river={:.1f}m settlements={} (slots={}, max_slope={:.2f}deg) scatter={} (violations={}) baked_cells={} hash=0x{:016x} sha256={}",
                        env.spec.name, env.spec.seed, env.spec.world_size_m, env.spec.resolution, env.spec.resolution,
                        env.biome_count_present, env.carved_road_length_m, env.carved_river_length_m,
                        env.settlements.size(), env.total_settlement_slots, env.max_settlement_interior_slope_deg,
                        env.scatter_instances.size(), env.excluded_scatter_violations,
                        bake_opt ? bake_opt->baked_cell_count : 0u,
                        env.hashes.combined_fnv1a, env.hashes.combined_sha256);
                }
            }
        }
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (rc != 0) {
        return fail_cmd(err_code_out.empty() ? "error" : err_code_out, err_msg_out);
    }
    if (live_bytes != 0ULL) {
        return fail_cmd("memory_leak",
                        std::format("Memory leak detected after pcg-generate: {} bytes live", live_bytes));
    }

    if (json_out) {
        summary_json.set("live_bytes", live_bytes);
        const std::string txt = stratum::scene::dump_json(summary_json, 2);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    } else {
        std::printf("%s live_bytes=%llu\n", human_summary.c_str(), static_cast<unsigned long long>(live_bytes));
    }
    return 0;
}

int cmd_collab(int argc, char** argv) {
    bool json_out = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--json") {
            json_out = true;
        }
    }
    if (json_out) {
        stratum::set_log_stderr_only(true);
    }

    auto emit_json = [](const stratum::scene::JsonValue& obj) {
        const std::string txt = stratum::scene::dump_json(obj, 2);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    };

    auto fail_cmd = [&](std::string_view code,
                        std::string_view msg,
                        const stratum::scene::JsonValue* extra = nullptr) -> int {
        if (json_out) {
            stratum::scene::JsonValue err = stratum::scene::JsonValue::make_object();
            err.set("ok", false);
            err.set("command", "collab");
            err.set("error_code", std::string(code));
            err.set("error", std::string(msg));
            if (extra && extra->is_object()) {
                for (const auto& [k, v] : extra->object_val) {
                    err.set(k, v);
                }
            }
            err.set("live_bytes", stratum::MemoryTracker::total_live_bytes());
            emit_json(err);
        } else {
            std::fprintf(stderr, "collab error (%.*s): %.*s\n",
                         static_cast<int>(code.size()), code.data(),
                         static_cast<int>(msg.size()), msg.data());
        }
        return 1;
    };

    std::filesystem::path world_dir;
    std::string op;
    std::string author_id;
    std::string session_id;
    std::string cell_id;
    std::string layer_name;
    std::string entity_name;
    std::string lease_id;
    std::string base_revision;
    std::string policy_str = "fail";
    std::filesystem::path scene_file;
    std::filesystem::path base_scene_file;
    std::filesystem::path out_path;
    std::optional<int32_t> priority_opt;
    uint64_t ttl_ms = stratum::world::kDefaultLeaseTtlMs;
    bool active_only = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "-h" || a == "--help") {
            std::fprintf(stdout,
                "Usage: %s collab --world <dir> --op <op> [options]\n"
                "  --world <dir>            Collaborative world directory\n"
                "  --op <op>                init | acquire-lease | renew-lease | release-lease |\n"
                "                           list-leases | commit-layer | compose-cell | merge-check\n"
                "  --author <id>            Author identifier\n"
                "  --session <id>           Optional session identifier\n"
                "  --cell <cell_id>         Partition cell identifier (e.g. cell_0_0)\n"
                "  --layer <layer_name>     Layer name (e.g. architecture, lighting, gameplay_encounters, vfx_dressing)\n"
                "  --entity <entity_name>   Entity name (switches lease scope to entity)\n"
                "  --priority <i32>         Explicit deterministic layer priority [-1000000, 1000000]\n"
                "  --ttl-ms <u64>           Lease TTL in ms [100, 86400000]\n"
                "  --lease-id <id>          Lease identifier for renew/release/commit\n"
                "  --scene-file <path>      Scene (.stscene) file for commit-layer or merge-check\n"
                "  --base-scene-file <path> Optional explicit base .stscene for 3-way merge\n"
                "  --base-revision <rev>    Expected revision ('sha256:<64-hex>' or '<absent>')\n"
                "  --policy <p>             fail | merge | force (default: fail)\n"
                "  --active-only            Filter list-leases to active leases only\n"
                "  --out <path>             Output .stscene path for compose-cell\n"
                "  --json                   Emit pure structured JSON to stdout\n",
                argv[0]);
            return 0;
        }
        if (a == "--json") continue;
        if (a == "--active-only") { active_only = true; continue; }

        auto need_val = [&]() -> std::optional<std::string_view> {
            if (i + 1 >= argc) return std::nullopt;
            ++i;
            return std::string_view(argv[i]);
        };

        if (a == "--world") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --world");
            world_dir = std::filesystem::path(*v);
        } else if (a == "--op") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --op");
            op = std::string(*v);
        } else if (a == "--author") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --author");
            author_id = std::string(*v);
        } else if (a == "--session") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --session");
            session_id = std::string(*v);
        } else if (a == "--cell") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --cell");
            cell_id = std::string(*v);
        } else if (a == "--layer") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --layer");
            layer_name = std::string(*v);
        } else if (a == "--entity") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --entity");
            entity_name = std::string(*v);
        } else if (a == "--lease-id") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --lease-id");
            lease_id = std::string(*v);
        } else if (a == "--scene-file") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --scene-file");
            scene_file = std::filesystem::path(*v);
        } else if (a == "--base-scene-file") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --base-scene-file");
            base_scene_file = std::filesystem::path(*v);
        } else if (a == "--base-revision") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --base-revision");
            base_revision = std::string(*v);
        } else if (a == "--policy") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --policy");
            policy_str = std::string(*v);
        } else if (a == "--out") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --out");
            out_path = std::filesystem::path(*v);
        } else if (a == "--ttl-ms") {
            auto v = need_val();
            if (!v || v->empty() || (*v)[0] == '-') {
                return fail_cmd("invalid_argument", "Invalid --ttl-ms value");
            }
            uint64_t parsed = 0ULL;
            const auto r = std::from_chars(v->data(), v->data() + v->size(), parsed, 10);
            if (r.ec != std::errc{} || r.ptr != v->data() + v->size() ||
                parsed < stratum::world::kMinLeaseTtlMs || parsed > stratum::world::kMaxLeaseTtlMs) {
                return fail_cmd("invalid_argument", "Invalid --ttl-ms (must be in [100, 86400000])");
            }
            ttl_ms = parsed;
        } else if (a == "--priority") {
            auto v = need_val();
            if (!v || v->empty()) return fail_cmd("invalid_argument", "Missing value for --priority");
            int32_t parsed = 0;
            const auto r = std::from_chars(v->data(), v->data() + v->size(), parsed, 10);
            if (r.ec != std::errc{} || r.ptr != v->data() + v->size() ||
                parsed < stratum::world::kMinLayerPriority || parsed > stratum::world::kMaxLayerPriority) {
                return fail_cmd("invalid_argument", "Invalid --priority (must be in [-1000000, 1000000])");
            }
            priority_opt = parsed;
        } else {
            return fail_cmd("invalid_argument", "Unknown collab option: " + std::string(a));
        }
    }

    if (world_dir.empty()) {
        return fail_cmd("invalid_argument", "collab requires --world <dir>");
    }
    if (op.empty()) {
        return fail_cmd("invalid_argument", "collab requires --op <op>");
    }

    stratum::scene::JsonValue result_json = stratum::scene::JsonValue::make_object();
    stratum::scene::JsonValue extra_err = stratum::scene::JsonValue::make_object();
    std::string human_msg;
    std::string err_code;
    std::string err_msg;
    int rc = 0;

    {
        if (op == "init") {
            auto res = stratum::world::init_collab_world(world_dir);
            if (!res) {
                err_code = "error";
                err_msg = res.error().message;
                rc = 1;
            } else {
                result_json.set("ok", true);
                result_json.set("command", "collab");
                result_json.set("op", "init");
                result_json.set("world_name", res->world_name);
                result_json.set("cell_count", static_cast<uint64_t>(res->cell_ids.size()));
                result_json.set("layer_count", static_cast<uint64_t>(res->layers.size()));
                stratum::scene::JsonValue cells_arr = stratum::scene::JsonValue::make_array();
                for (const std::string& cid : res->cell_ids) cells_arr.push_back(cid);
                result_json.set("cells", std::move(cells_arr));
                human_msg = std::format("Initialized collaborative world '{}' ({} cells, {} layers)",
                                        res->world_name, res->cell_ids.size(), res->layers.size());
            }
        } else if (op == "acquire-lease") {
            stratum::world::AcquireLeaseRequest req{};
            req.scope = entity_name.empty() ? stratum::world::LeaseScope::CellLayer
                                            : stratum::world::LeaseScope::Entity;
            req.cell_id = cell_id;
            req.layer_name = layer_name;
            req.entity_name = entity_name;
            req.author_id = author_id;
            req.session_id = session_id;
            req.ttl_ms = ttl_ms;
            req.hold_kernel_lock = false;

            stratum::world::LeaseConflictInfo cf{};
            auto res = stratum::world::acquire_lease(world_dir, req, &cf);
            if (!res) {
                err_code = (res.error().code == stratum::ErrorCode::Conflict) ? "conflict" : "validation_error";
                err_msg = res.error().message;
                if (res.error().code == stratum::ErrorCode::Conflict) {
                    extra_err.set("conflict", stratum::world::lease_conflict_to_json(cf));
                }
                rc = 1;
            } else {
                result_json.set("ok", true);
                result_json.set("command", "collab");
                result_json.set("op", "acquire-lease");
                result_json.set("lease", stratum::world::collab_lease_to_json(*res));
                human_msg = std::format("Acquired lease '{}' on {} ({}) for author '{}'",
                                        res->lease_id, res->cell_id,
                                        stratum::world::lease_scope_to_string(res->scope),
                                        res->author_id);
            }
        } else if (op == "renew-lease") {
            stratum::world::RenewLeaseRequest req{};
            req.lease_id = lease_id;
            req.author_id = author_id;
            req.cell_id = cell_id;
            req.ttl_ms = ttl_ms;
            auto res = stratum::world::renew_lease(world_dir, req);
            if (!res) {
                err_code = (res.error().code == stratum::ErrorCode::Conflict) ? "conflict" : "error";
                err_msg = res.error().message;
                rc = 1;
            } else {
                result_json.set("ok", true);
                result_json.set("command", "collab");
                result_json.set("op", "renew-lease");
                result_json.set("lease", stratum::world::collab_lease_to_json(*res));
                human_msg = std::format("Renewed lease '{}' until {}", res->lease_id, res->expires_epoch_ms);
            }
        } else if (op == "release-lease") {
            stratum::world::ReleaseLeaseRequest req{};
            req.lease_id = lease_id;
            req.author_id = author_id;
            req.cell_id = cell_id;
            auto st = stratum::world::release_lease(world_dir, req);
            if (!st) {
                err_code = (st.error().code == stratum::ErrorCode::Conflict) ? "conflict" : "error";
                err_msg = st.error().message;
                rc = 1;
            } else {
                result_json.set("ok", true);
                result_json.set("command", "collab");
                result_json.set("op", "release-lease");
                result_json.set("released", true);
                result_json.set("lease_id", lease_id);
                human_msg = std::format("Released lease '{}'", lease_id);
            }
        } else if (op == "list-leases") {
            stratum::world::ListLeasesFilter flt{};
            flt.cell_id = cell_id;
            flt.layer_name = layer_name;
            flt.author_id = author_id;
            flt.active_only = active_only;
            auto res = stratum::world::list_leases(world_dir, flt);
            if (!res) {
                err_code = "error";
                err_msg = res.error().message;
                rc = 1;
            } else {
                result_json.set("ok", true);
                result_json.set("command", "collab");
                result_json.set("op", "list-leases");
                stratum::scene::JsonValue arr = stratum::scene::JsonValue::make_array();
                uint32_t active_n = 0u;
                for (const auto& l : *res) {
                    if (l.is_active) ++active_n;
                    arr.push_back(stratum::world::collab_lease_to_json(l));
                }
                result_json.set("lease_count", static_cast<uint64_t>(res->size()));
                result_json.set("active_lease_count", static_cast<uint64_t>(active_n));
                result_json.set("leases", std::move(arr));
                human_msg = std::format("Listed {} lease(s) ({} active)", res->size(), active_n);
            }
        } else if (op == "commit-layer" || op == "merge-check") {
            stratum::world::CollabCommitPolicy policy = stratum::world::CollabCommitPolicy::FailOnConflict;
            if (!stratum::world::parse_collab_commit_policy(policy_str, policy)) {
                err_code = "invalid_argument";
                err_msg = "Invalid --policy '" + policy_str + "' (expected fail|merge|force)";
                rc = 1;
            } else if (scene_file.empty()) {
                err_code = "invalid_argument";
                err_msg = op + " requires --scene-file <path>";
                rc = 1;
            } else {
                auto loaded_scene = stratum::scene::load_stscene(scene_file);
                if (!loaded_scene) {
                    err_code = "parse_error";
                    err_msg = loaded_scene.error().message;
                    rc = 1;
                } else {
                    stratum::world::CommitLayerRequest req{};
                    req.cell_id = cell_id;
                    req.layer_name = layer_name;
                    req.author_id = author_id;
                    req.session_id = session_id;
                    req.lease_id = lease_id;
                    req.policy = policy;
                    req.scene = std::move(*loaded_scene);
                    if (priority_opt) {
                        req.layer_priority = *priority_opt;
                        req.has_explicit_priority = true;
                    }
                    if (!base_scene_file.empty()) {
                        auto base_loaded = stratum::scene::load_stscene(base_scene_file);
                        if (!base_loaded) {
                            err_code = "parse_error";
                            err_msg = base_loaded.error().message;
                            rc = 1;
                        } else {
                            req.base_scene = std::move(*base_loaded);
                        }
                    }
                    if (rc == 0) {
                        if (base_revision.empty() || base_revision == "<absent>") {
                            req.condition = (policy == stratum::world::CollabCommitPolicy::ForceReplace)
                                ? stratum::scene::SceneWriteCondition::force_replace()
                                : stratum::scene::SceneWriteCondition::must_be_absent();
                        } else {
                            req.condition = stratum::scene::SceneWriteCondition::expected(base_revision);
                        }

                        if (op == "commit-layer") {
                            stratum::world::CommitConflictInfo cf{};
                            auto cres = stratum::world::commit_layer(world_dir, req, &cf);
                            if (!cres) {
                                err_code = (cres.error().code == stratum::ErrorCode::Conflict) ? "conflict" : "error";
                                err_msg = cres.error().message;
                                if (cf.is_lease_conflict && cf.lease_conflict) {
                                    extra_err.set("lease_conflict",
                                                  stratum::world::lease_conflict_to_json(*cf.lease_conflict));
                                }
                                if (cf.is_revision_conflict) {
                                    extra_err.set("expected_revision", cf.revision_conflict.expected_revision);
                                    extra_err.set("actual_revision", cf.revision_conflict.actual_revision);
                                }
                                if (cf.is_merge_conflict) {
                                    stratum::scene::JsonValue carr = stratum::scene::JsonValue::make_array();
                                    for (const auto& fc : cf.field_conflicts) {
                                        carr.push_back(stratum::world::collab_field_conflict_to_json(fc));
                                    }
                                    extra_err.set("conflicts", std::move(carr));
                                }
                                rc = 1;
                            } else {
                                result_json.set("ok", true);
                                result_json.set("command", "collab");
                                result_json.set("op", "commit-layer");
                                result_json.set("cell_id", cres->layer.cell_id);
                                result_json.set("layer_name", cres->layer.layer_name);
                                result_json.set("layer_path", cres->layer_rel_path);
                                result_json.set("revision", cres->layer.revision);
                                result_json.set("previous_revision", cres->previous_revision);
                                result_json.set("merged", cres->merged);
                                result_json.set("entity_count", static_cast<uint64_t>(cres->layer.scene.entities.size()));
                                human_msg = std::format("Committed '{}/{}' rev={} merged={} entities={}",
                                                        cres->layer.cell_id, cres->layer.layer_name,
                                                        cres->layer.revision, cres->merged ? "true" : "false",
                                                        cres->layer.scene.entities.size());
                            }
                        } else {
                            auto mres = stratum::world::check_layer_merge(world_dir, req);
                            if (!mres) {
                                err_code = (mres.error().code == stratum::ErrorCode::Conflict) ? "conflict" : "error";
                                err_msg = mres.error().message;
                                rc = 1;
                            } else if (!mres->clean) {
                                err_code = "conflict";
                                err_msg = std::format("Merge check found {} conflict(s)", mres->conflicts.size());
                                stratum::scene::JsonValue carr = stratum::scene::JsonValue::make_array();
                                for (const auto& fc : mres->conflicts) {
                                    carr.push_back(stratum::world::collab_field_conflict_to_json(fc));
                                }
                                extra_err.set("conflicts", std::move(carr));
                                extra_err.set("remote_revision", mres->remote_revision);
                                rc = 1;
                            } else {
                                result_json.set("ok", true);
                                result_json.set("command", "collab");
                                result_json.set("op", "merge-check");
                                result_json.set("clean", true);
                                result_json.set("remote_exists", mres->remote_exists);
                                result_json.set("remote_revision", mres->remote_revision);
                                result_json.set("conflict_count", static_cast<uint64_t>(0u));
                                result_json.set("merged_entity_count",
                                                static_cast<uint64_t>(mres->merged_scene.entities.size()));
                                human_msg = std::format("Merge check clean ({} entities, 0 conflicts)",
                                                        mres->merged_scene.entities.size());
                            }
                        }
                    }
                }
            }
        } else if (op == "compose-cell") {
            auto comp = stratum::world::compose_cell_scene(world_dir, cell_id);
            if (!comp) {
                err_code = "error";
                err_msg = comp.error().message;
                rc = 1;
            } else {
                if (!out_path.empty()) {
                    if (auto sst = stratum::scene::save_stscene(out_path, comp->scene); !sst) {
                        err_code = "io_error";
                        err_msg = sst.error().message;
                        rc = 1;
                    }
                }
                if (rc == 0) {
                    result_json.set("ok", true);
                    result_json.set("command", "collab");
                    result_json.set("op", "compose-cell");
                    result_json.set("cell_id", comp->cell_id);
                    result_json.set("composed_revision", comp->composed_revision);
                    result_json.set("entity_count", static_cast<uint64_t>(comp->scene.entities.size()));
                    stratum::scene::JsonValue larr = stratum::scene::JsonValue::make_array();
                    for (const std::string& ln : comp->applied_layers) larr.push_back(ln);
                    result_json.set("applied_layers", std::move(larr));
                    stratum::scene::JsonValue parr = stratum::scene::JsonValue::make_array();
                    std::vector<std::string> pkeys;
                    pkeys.reserve(comp->entity_provenance.size());
                    for (const auto& [k, _] : comp->entity_provenance) pkeys.push_back(k);
                    std::sort(pkeys.begin(), pkeys.end());
                    for (const std::string& k : pkeys) {
                        parr.push_back(stratum::world::entity_provenance_to_json(comp->entity_provenance.at(k)));
                    }
                    result_json.set("provenance", std::move(parr));
                    if (!out_path.empty()) {
                        result_json.set("out_path", out_path.string());
                    }
                    human_msg = std::format("Composed cell '{}' ({} layers, {} entities, rev={})",
                                            comp->cell_id, comp->applied_layers.size(),
                                            comp->scene.entities.size(), comp->composed_revision);
                }
            }
        } else {
            err_code = "invalid_argument";
            err_msg = "Unknown collab --op '" + op + "'";
            rc = 1;
        }
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (rc != 0) {
        return fail_cmd(err_code.empty() ? "error" : err_code, err_msg, &extra_err);
    }
    if (live_bytes != 0ULL) {
        return fail_cmd("memory_leak",
                        std::format("Memory leak detected after collab: {} bytes live", live_bytes));
    }

    if (json_out) {
        result_json.set("live_bytes", live_bytes);
        emit_json(result_json);
    } else {
        std::printf("%s live_bytes=%llu\n", human_msg.c_str(), static_cast<unsigned long long>(live_bytes));
    }
    return 0;
}

void print_validate_lwc_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s validate-lwc [options]\n"
        "  --distances <csv>          Comma-separated world offsets in meters (default: 0,2000,10000,100000)\n"
        "  --gpu <0|1>                Enable (1) or disable (0) Vulkan GPU precision & velocity checks\n"
        "  --backend <kind>           Validation backend: cpu|vulkan|software\n"
        "  --width <W>                Render width in pixels (64..1280, default 320)\n"
        "  --height <H>               Render height in pixels (64..720, default 180)\n"
        "  --sync-validation          Require Khronos VVL + Vulkan Synchronization Validation\n"
        "  --json                     Emit pure structured JSON report to stdout\n"
        "  -h, --help                 Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

int cmd_validate_lwc(int argc, char** argv) {
    const std::string_view argv0 = (argc > 0 && argv[0]) ? std::string_view(argv[0]) : std::string_view("stratum");

    bool json_out = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--json") {
            json_out = true;
            break;
        }
    }

    struct LwcLogStderrGuard {
        bool prev = false;
        bool active = false;
        explicit LwcLogStderrGuard(bool on) : prev(stratum::is_log_stderr_only()), active(on) {
            if (active) stratum::set_log_stderr_only(true);
        }
        ~LwcLogStderrGuard() noexcept {
            if (active) stratum::set_log_stderr_only(prev);
        }
    } log_guard{json_out};

    auto emit_error = [&](std::string_view code, std::string_view msg, int exit_rc) -> int {
        if (json_out) {
            stratum::scene::JsonValue err = stratum::scene::JsonValue::make_object();
            err.set("ok", false);
            err.set("passed", false);
            err.set("command", "validate-lwc");
            err.set("error_code", std::string(code));
            err.set("error", std::string(msg));
            err.set("live_bytes", stratum::MemoryTracker::total_live_bytes());
            const std::string txt = stratum::scene::dump_json(err, 2);
            std::fwrite(txt.data(), 1, txt.size(), stdout);
            std::fputc('\n', stdout);
            std::fflush(stdout);
        } else {
            std::fprintf(stderr, "validate-lwc error (%.*s): %.*s\n",
                         static_cast<int>(code.size()), code.data(),
                         static_cast<int>(msg.size()), msg.data());
        }
        return exit_rc;
    };

    std::vector<double> distances{0.0, 2000.0, 10000.0, 100000.0};
    std::string backend;
    std::optional<bool> gpu_opt;
    uint32_t width = 320u;
    uint32_t height = 180u;
    bool sync_validation = false;

    auto need_val = [&](int& idx) -> const char* {
        if (idx + 1 >= argc) {
            return nullptr;
        }
        return argv[++idx];
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_validate_lwc_usage(stdout, argv0);
            return 0;
        } else if (arg == "--json") {
            json_out = true;
        } else if (arg == "--sync-validation") {
            sync_validation = true;
        } else if (arg == "--distances") {
            const char* v = need_val(i);
            if (!v) return emit_error("invalid_argument", "Missing value for --distances", 2);
            distances.clear();
            std::string_view csv(v);
            if (csv.empty()) {
                return emit_error("invalid_argument", "Empty --distances list", 2);
            }
            size_t pos = 0u;
            while (pos <= csv.size()) {
                const size_t comma = csv.find(',', pos);
                const std::string_view tok = (comma == std::string_view::npos)
                    ? csv.substr(pos)
                    : csv.substr(pos, comma - pos);
                if (tok.empty()) {
                    return emit_error("invalid_argument", "Empty token in --distances CSV", 2);
                }
                double dval = 0.0;
                const auto fc = stratum::core::from_chars_fp(tok.data(), tok.data() + tok.size(), dval);
                if (fc.ec != std::errc{} || fc.ptr != tok.data() + tok.size() || !std::isfinite(dval)) {
                    return emit_error("invalid_argument",
                                      "Invalid numeric distance in --distances: " + std::string(tok), 2);
                }
                if (dval < 0.0 || dval > stratum::kMaxWorldCoordMeters) {
                    return emit_error("out_of_bounds",
                                      "Distance out of valid range [0, 1e7]: " + std::string(tok), 2);
                }
                distances.push_back(dval);
                if (comma == std::string_view::npos) break;
                pos = comma + 1u;
            }
            if (distances.empty() || distances.size() > 32u) {
                return emit_error("invalid_argument", "Invalid count of distances (expected 1..32)", 2);
            }
        } else if (arg == "--gpu") {
            const char* v = need_val(i);
            if (!v) return emit_error("invalid_argument", "Missing value for --gpu", 2);
            const std::string_view sv(v);
            if (sv == "0" || sv == "false") {
                gpu_opt = false;
            } else if (sv == "1" || sv == "true") {
                gpu_opt = true;
            } else {
                return emit_error("invalid_argument",
                                  "Invalid --gpu value '" + std::string(v) + "' (expected 0 or 1)", 2);
            }
        } else if (arg == "--backend") {
            const char* v = need_val(i);
            if (!v) return emit_error("invalid_argument", "Missing value for --backend", 2);
            backend = v;
            if (backend != "cpu" && backend != "vulkan" && backend != "software") {
                return emit_error("invalid_argument",
                                  "Invalid --backend '" + backend + "' (expected cpu|vulkan|software)", 2);
            }
        } else if (arg == "--width") {
            const char* v = need_val(i);
            if (!v) return emit_error("invalid_argument", "Missing value for --width", 2);
            if (!parse_u32(v, width) || width < 64u || width > 1280u) {
                return emit_error("invalid_argument", "Invalid --width (expected 64..1280)", 2);
            }
        } else if (arg == "--height") {
            const char* v = need_val(i);
            if (!v) return emit_error("invalid_argument", "Missing value for --height", 2);
            if (!parse_u32(v, height) || height < 64u || height > 720u) {
                return emit_error("invalid_argument", "Invalid --height (expected 64..720)", 2);
            }
        } else {
            return emit_error("invalid_argument", "Unknown validate-lwc option: " + std::string(arg), 2);
        }
    }

    // Resolve backend + gpu flags cleanly
    if (backend.empty()) {
        if (gpu_opt.has_value()) {
            backend = *gpu_opt ? "vulkan" : "cpu";
        } else {
#if defined(STRATUM_NO_VULKAN)
            backend = "cpu";
#else
            backend = "vulkan";
#endif
        }
    }
    const bool run_gpu = gpu_opt.value_or(backend == "vulkan");
    if (backend == "cpu" && gpu_opt.has_value() && *gpu_opt) {
        return emit_error("invalid_argument", "Conflicting flags: --backend cpu cannot be combined with --gpu 1", 2);
    }
    if (backend == "vulkan" && gpu_opt.has_value() && !*gpu_opt) {
        return emit_error("invalid_argument", "Conflicting flags: --backend vulkan cannot be combined with --gpu 0", 2);
    }
#if defined(STRATUM_NO_VULKAN)
    (void)sync_validation;
    if (backend == "vulkan" || run_gpu) {
        return emit_error("unsupported", "Vulkan GPU LWC validation is unavailable in STRATUM_NO_VULKAN CPU-only builds", 1);
    }
#endif

    // Ensure 0.0 reference is included in comparisons (without duplicating if user passed 0)
    bool has_zero_ref = false;
    for (double d : distances) {
        if (d == 0.0) {
            has_zero_ref = true;
            break;
        }
    }

    struct DistanceResult {
        double distance_m = 0.0;
        double float32_ulp_m = 0.0;
        double float64_ulp_m = 0.0;
        double physics_pos_err_m = 0.0;
        double raycast_err_m = 0.0;
        double cc_err_m = 0.0;
        double audio_gain_err = 0.0;
        double network_pos_err_m = 0.0;
        bool render_checked = false;
        double render_psnr_db = 0.0;
        double render_ssim = 0.0;
        bool render_exact = false;
        bool passed = true;
    };

    std::vector<DistanceResult> results;
    std::vector<std::string> failures;
    bool det2_save_parity_ok = true;
    bool rebase_velocity_checked = false;
    bool rebase_velocity_ok = true;
    double rebase_velocity_max_diff = 0.0;
    double rebase_taa_psnr_db = 0.0;
    double rebase_taa_ssim = 0.0;
    uint64_t vk_validation_errors = 0ULL;

    {
        // Helper: run deterministic physics + raycast + CC scenario at world origin (d, y_d, -d)
        struct PhysRunOutcome {
            stratum::Vec3 box_rel_pos{0.0f, 0.0f, 0.0f};
            float ray_dist = 0.0f;
            stratum::Vec3 cc_rel_pos{0.0f, 0.0f, 0.0f};
            uint64_t state_hash = 0ULL;
        };

        auto run_physics_at = [](double dist_m) -> stratum::Result<PhysRunOutcome> {
            stratum::runtime::SimulationSession sess;
            stratum::runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.enable_scripts = false;
            scfg.enable_ui = false;
            scfg.rng_seed = 16001ULL;
            if (auto st = sess.init(scfg); !st) return std::unexpected(st.error());

            const stratum::WorldCoord3 base_world{dist_m, 0.0, -dist_m};
            const stratum::WorldCoord3 start_origin = base_world + stratum::WorldCoord3{-128.0, 0.0, 128.0};
            if (start_origin.is_within_bounds(stratum::kMaxWorldCoordMeters) &&
                start_origin != stratum::WorldCoord3::zero()) {
                if (auto rst = sess.rebase_world_origin(start_origin); !rst) return std::unexpected(rst.error());
            }
            const stratum::Vec3 local_anchor = stratum::world_to_local(base_world, sess.world_origin());

            auto& w = sess.world();
            // Ground box
            const stratum::ecs::Entity ground = w.create_entity();
            stratum::ecs::NameComponent gname{};
            gname.set_name("Ground");
            w.add_component(ground, gname);
            w.add_component(ground, stratum::ecs::PersistentIdComponent{1ULL, 1ULL});
            stratum::ecs::TransformComponent gtf{};
            gtf.position = (local_anchor + stratum::Vec3(0.0f, -0.5f, 0.0f)).to_float3();
            w.add_component(ground, gtf);
            stratum::ecs::RigidBodyDescComponent grb{};
            grb.type = stratum::ecs::BodyType::Static;
            w.add_component(ground, grb);
            stratum::ecs::ColliderDescComponent gcol{};
            gcol.shape = stratum::ecs::ShapeType::Box;
            gcol.half_extents = stratum::Float3{25.0f, 0.5f, 25.0f};
            w.add_component(ground, gcol);

            // Falling dynamic cube
            const stratum::ecs::Entity box = w.create_entity();
            stratum::ecs::NameComponent bname{};
            bname.set_name("DropBox");
            w.add_component(box, bname);
            w.add_component(box, stratum::ecs::PersistentIdComponent{1ULL, 2ULL});
            stratum::ecs::TransformComponent btf{};
            btf.position = (local_anchor + stratum::Vec3(1.25f, 4.0f, -0.75f)).to_float3();
            w.add_component(box, btf);
            stratum::ecs::RigidBodyDescComponent brb{};
            brb.type = stratum::ecs::BodyType::Dynamic;
            brb.mass = 2.0f;
            brb.restitution = 0.25f;
            brb.linear_velocity = stratum::Float3{1.5f, 0.0f, -0.5f};
            w.add_component(box, brb);
            stratum::ecs::ColliderDescComponent bcol{};
            bcol.shape = stratum::ecs::ShapeType::Box;
            bcol.half_extents = stratum::Float3{0.5f, 0.5f, 0.5f};
            w.add_component(box, bcol);

            // Character controller entity
            const stratum::ecs::Entity cc_ent = w.create_entity();
            stratum::ecs::NameComponent cname{};
            cname.set_name("HeroCC");
            w.add_component(cc_ent, cname);
            w.add_component(cc_ent, stratum::ecs::PersistentIdComponent{1ULL, 3ULL});
            stratum::ecs::TransformComponent ctf{};
            ctf.position = (local_anchor + stratum::Vec3(-2.0f, 1.2f, 0.5f)).to_float3();
            w.add_component(cc_ent, ctf);
            w.add_component(cc_ent, stratum::ecs::CharacterControllerComponent{});

            sess.set_has_scene(true);
            stratum::ecs::propagate_transforms(w);
            sess.physics().sync_from_ecs(w);
            sess.sync_character_controllers_from_ecs();

            stratum::runtime::SimulationEntityDrive drive{};
            drive.entity = "HeroCC";
            drive.has_move_vel = true;
            drive.move_vel = stratum::Float3{2.5f, 0.0f, -1.0f};
            sess.set_entity_drives({drive});

            if (auto st = sess.step_exact_ticks(60u); !st) return std::unexpected(st.error());

            // Mid-run rebase onto base_world (+128 m X, -128 m Z) and simulate 30 more ticks to verify zero drift!
            if (base_world != sess.world_origin().origin_world_m) {
                if (auto rst = sess.rebase_world_origin(base_world); !rst) return std::unexpected(rst.error());
            }
            if (auto st = sess.step_exact_ticks(30u); !st) return std::unexpected(st.error());

            PhysRunOutcome out{};
            const stratum::WorldCoord3 box_w =
                sess.local_to_world_coord(stratum::Vec3(w.get<stratum::ecs::TransformComponent>(box)->position));
            const stratum::WorldCoord3 cc_w =
                sess.local_to_world_coord(stratum::Vec3(w.get<stratum::ecs::TransformComponent>(cc_ent)->position));
            out.box_rel_pos = stratum::world_to_local(box_w, base_world);
            out.cc_rel_pos = stratum::world_to_local(cc_w, base_world);

            const stratum::Vec3 ray_origin = stratum::world_to_local(
                base_world + stratum::WorldCoord3{0.0, 5.0, 0.0}, sess.world_origin());
            const stratum::physics::RaycastHit rhit =
                sess.physics().raycast(ray_origin, stratum::Vec3(0.0f, -1.0f, 0.0f), 20.0f);
            out.ray_dist = rhit.hit ? rhit.distance : -1.0f;
            out.state_hash = sess.compute_simulation_state_hash();
            sess.shutdown();
            return out;
        };

        auto run_audio_at = [](double dist_m) -> stratum::Result<stratum::audio::SpatialParams> {
            const stratum::WorldCoord3 base_world{dist_m, 0.0, -dist_m};
            const stratum::SectorCoord3 sec = stratum::world_to_sector(base_world, stratum::kDefaultSectorSizeMeters);
            const stratum::WorldCoord3 origin_w = stratum::sector_to_origin_world(sec, stratum::kDefaultSectorSizeMeters);
            const stratum::Vec3 l_pos = stratum::world_to_local(base_world, origin_w);
            const stratum::Vec3 s_pos = stratum::world_to_local(base_world + stratum::WorldCoord3{6.5, 1.2, -3.25}, origin_w);
            return stratum::audio::compute_spatial_gains(
                l_pos, stratum::Vec3(0.0f, 0.0f, -1.0f), stratum::Vec3(0.0f, 1.0f, 0.0f),
                stratum::Vec3::zero(), s_pos, stratum::Vec3::zero(), 1.0f, 50.0f, 48000u);
        };

        auto run_network_at = [](double dist_m) -> stratum::Result<double> {
            const stratum::WorldCoord3 truth{dist_m + 0.37125, std::min(dist_m * 0.005, 500.0) + 0.1234, -dist_m - 0.8195};
            stratum::network::NetLwcEntityState tx{};
            tx.net_id = 42u;
            tx.world_position = truth;
            tx.rotation = stratum::Quat::from_axis_angle(stratum::Vec3::unit_y(), 0.5f);
            tx.velocity = stratum::Float3{1.0f, -2.0f, 0.5f};
            tx.flags = stratum::network::NetEntityState::kFlagOwned;

            std::array<uint8_t, stratum::network::NetLwcEntityState::kWireSize> wire{};
            stratum::network::SpanWriter sw(wire);
            if (auto st = stratum::network::write_lwc_entity_state(sw, tx); !st) {
                return std::unexpected(st.error());
            }
            stratum::network::ByteReader br(sw.written());
            stratum::network::NetLwcEntityState rx{};
            if (auto st = stratum::network::read_lwc_entity_state(br, rx); !st) {
                return std::unexpected(st.error());
            }
            return truth.distance(rx.world_position);
        };

        // Helper to build identical PBR + shadow + terrain scene at (dist_m, elev_m, -dist_m)
        auto build_lwc_render_scene = [](stratum::ecs::World& world,
                                         stratum::assets::AssetRegistry& assets,
                                         double dist_m,
                                         bool use_camera_relative_world_coords) {
            const double elev_m = (dist_m >= 100000.0) ? 500.0 : ((dist_m >= 10000.0) ? 120.0 : 0.0);
            const stratum::WorldCoord3 base_w{dist_m, elev_m, -dist_m};
            const stratum::WorldCoord3 origin_w = use_camera_relative_world_coords
                ? stratum::WorldCoord3::zero()
                : base_w;

            auto make_local = [&](const stratum::WorldCoord3& rel) -> stratum::Float3 {
                return stratum::world_to_local(base_w + rel, origin_w).to_float3();
            };

            const uint64_t cube_id = assets.load_mesh("proc://cube").value();
            const uint64_t sphere_id = assets.load_mesh("proc://sphere").value();
            const uint64_t plane_id = assets.load_mesh("proc://plane").value();

            auto add_mesh_ent = [&](std::string_view nm, uint64_t mid,
                                    stratum::WorldCoord3 rel_pos, stratum::Quat rot, stratum::Float3 scl,
                                    stratum::Float4 albedo, float rough, float metal, bool cast_shadows) {
                const stratum::ecs::Entity e = world.create_entity();
                stratum::ecs::NameComponent nc{};
                nc.set_name(nm);
                world.add_component(e, nc);
                stratum::ecs::TransformComponent tf{};
                tf.position = make_local(rel_pos);
                tf.rotation = rot;
                tf.scale = scl;
                world.add_component(e, tf);
                if (use_camera_relative_world_coords) {
                    world.add_component(e, stratum::ecs::WorldCoordComponent{base_w + rel_pos});
                }
                stratum::ecs::MeshRendererComponent mr{};
                mr.mesh_asset_id = mid;
                mr.visible = true;
                mr.cast_shadows = cast_shadows;
                world.add_component(e, mr);
                stratum::ecs::MaterialComponent mat{};
                mat.base_color = albedo;
                mat.roughness = rough;
                mat.metallic = metal;
                world.add_component(e, mat);
                return e;
            };

            // Ground plane + terrain patch
            add_mesh_ent("Ground", plane_id, stratum::WorldCoord3{0.0, 0.0, 0.0},
                         stratum::Quat::identity(), stratum::Float3{28.0f, 1.0f, 28.0f},
                         stratum::Float4{0.34f, 0.42f, 0.30f, 1.0f}, 0.82f, 0.05f, false);
            // Hero pillar & metallic sphere casting shadows
            add_mesh_ent("HeroTower", cube_id, stratum::WorldCoord3{-1.8, 1.5, -1.2},
                         stratum::Quat::from_axis_angle(stratum::Vec3::unit_y(), 0.45f),
                         stratum::Float3{1.4f, 3.0f, 1.4f},
                         stratum::Float4{0.82f, 0.46f, 0.24f, 1.0f}, 0.38f, 0.15f, true);
            add_mesh_ent("HeroSphere", sphere_id, stratum::WorldCoord3{1.6, 1.0, -0.5},
                         stratum::Quat::identity(), stratum::Float3{1.0f, 1.0f, 1.0f},
                         stratum::Float4{0.28f, 0.58f, 0.88f, 1.0f}, 0.22f, 0.80f, true);
            add_mesh_ent("AccentCrate", cube_id, stratum::WorldCoord3{0.2, 0.6, 1.8},
                         stratum::Quat::from_axis_angle(stratum::Vec3::unit_y(), -0.35f),
                         stratum::Float3{1.2f, 1.2f, 1.2f},
                         stratum::Float4{0.86f, 0.78f, 0.32f, 1.0f}, 0.55f, 0.10f, true);

            // Directional sunlight
            const stratum::ecs::Entity sun = world.create_entity();
            stratum::ecs::DirectionalLightComponent dl{};
            dl.direction = stratum::Float3{-0.45f, -0.82f, -0.35f};
            dl.color = stratum::Float3{1.0f, 0.96f, 0.90f};
            dl.intensity = 3.2f;
            dl.cast_shadows = true;
            world.add_component(sun, dl);

            // Primary camera looking at hero cluster
            const stratum::ecs::Entity cam = world.create_entity();
            stratum::ecs::TransformComponent ctf{};
            const stratum::WorldCoord3 cam_rel{0.0, 3.6, 9.5};
            ctf.position = make_local(cam_rel);
            const stratum::Vec3 fwd = stratum::normalize(stratum::Vec3(0.0f, 1.0f, -0.4f) - stratum::Vec3(0.0f, 3.6f, 9.5f));
            const float pitch = std::asin(std::clamp(fwd.y, -1.0f, 1.0f));
            const float yaw = std::atan2(-fwd.x, -fwd.z);
            ctf.rotation = stratum::Quat::from_axis_angle(stratum::Vec3::unit_y(), yaw) *
                           stratum::Quat::from_axis_angle(stratum::Vec3::unit_x(), pitch);
            world.add_component(cam, ctf);
            if (use_camera_relative_world_coords) {
                world.add_component(cam, stratum::ecs::WorldCoordComponent{base_w + cam_rel});
            }
            stratum::ecs::CameraComponent cc{};
            cc.fov_y_deg = 55.0f;
            cc.near_z = 0.1f;
            cc.far_z = 300.0f;
            cc.primary = true;
            world.add_component(cam, cc);

            stratum::ecs::propagate_transforms(world);
        };

        auto rgba8_to_ppm = [](const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
            stratum::test::PpmImage img{};
            img.width = w;
            img.height = h;
            img.rgb.resize(static_cast<size_t>(w) * h * 3u);
            for (size_t i = 0u; i < static_cast<size_t>(w) * h; ++i) {
                img.rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
                img.rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
                img.rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
            }
            return img;
        };

        // Compute origin (0 m) baselines
        auto ref_phys_res = run_physics_at(0.0);
        if (!ref_phys_res) return emit_error("physics_error", ref_phys_res.error().message, 1);
        auto ref_audio_res = run_audio_at(0.0);
        if (!ref_audio_res) return emit_error("audio_error", ref_audio_res.error().message, 1);

        stratum::test::PpmImage ref_img{};
        bool have_ref_img = false;

        auto render_distance_image = [&](double dist_m, stratum::test::PpmImage& out_img) -> stratum::Status {
            stratum::ecs::World w;
            stratum::assets::AssetRegistry assets;
            build_lwc_render_scene(w, assets, dist_m, /*use_camera_relative_world_coords=*/(backend == "vulkan"));
            if (backend == "software") {
                stratum::rhi::SoftwareRhiBackend sw;
                stratum::rhi::RhiDeviceConfig rcfg{};
                rcfg.preferred_backend = stratum::rhi::RhiBackendKind::Software;
                rcfg.headless = true;
                rcfg.width = width;
                rcfg.height = height;
                rcfg.shadow_map_size = 256u;
                if (auto st = sw.init(rcfg); !st) return st;
                if (auto st = sw.render_world(w, assets); !st) {
                    sw.shutdown();
                    return std::unexpected(st.error());
                }
                std::vector<uint8_t> rgba;
                uint32_t rw = 0u, rh = 0u;
                auto rst = sw.readback_rgba8(rgba, rw, rh);
                sw.shutdown();
                if (!rst) return rst;
                out_img = rgba8_to_ppm(rgba, rw, rh);
                return {};
            }
#if !defined(STRATUM_NO_VULKAN)
            stratum::render::Renderer renderer;
            stratum::render::RendererConfig rcfg{};
            rcfg.headless = true;
            rcfg.width = width;
            rcfg.height = height;
            rcfg.enable_validation = true;
            rcfg.require_validation = sync_validation;
            rcfg.enable_sync_validation = sync_validation;
            rcfg.enable_camera_relative_rendering = true;
            if (auto st = renderer.init(rcfg); !st) return st;
            if (auto st = renderer.render_world(w, assets); !st) {
                renderer.shutdown();
                return std::unexpected(st.error());
            }
            std::vector<uint8_t> rgba;
            uint32_t rw = 0u, rh = 0u;
            auto rst = renderer.readback_ldr_rgba8(rgba, rw, rh);
            vk_validation_errors += renderer.context().validation_error_count();
            renderer.shutdown();
            if (!rst) return rst;
            out_img = rgba8_to_ppm(rgba, rw, rh);
            return {};
#else
            return std::unexpected(stratum::make_error(stratum::ErrorCode::Unsupported, "Vulkan disabled"));
#endif
        };

        if (backend == "vulkan" || backend == "software") {
            if (auto st = render_distance_image(0.0, ref_img); !st) {
                return emit_error("render_error", st.error().message, 1);
            }
            have_ref_img = true;
        }

        double max_dist_m = 0.0;
        for (double dist_m : distances) {
            max_dist_m = std::max(max_dist_m, dist_m);
            DistanceResult dr{};
            dr.distance_m = dist_m;
            dr.float32_ulp_m = stratum::float32_precision_ulp_m(dist_m);
            dr.float64_ulp_m = stratum::float64_precision_ulp_m(dist_m);

            auto pres = run_physics_at(dist_m);
            if (!pres) return emit_error("physics_error", pres.error().message, 1);
            dr.physics_pos_err_m = static_cast<double>(stratum::length(pres->box_rel_pos - ref_phys_res->box_rel_pos));
            dr.raycast_err_m = std::abs(static_cast<double>(pres->ray_dist - ref_phys_res->ray_dist));
            dr.cc_err_m = static_cast<double>(stratum::length(pres->cc_rel_pos - ref_phys_res->cc_rel_pos));

            auto ares = run_audio_at(dist_m);
            if (!ares) return emit_error("audio_error", ares.error().message, 1);
            dr.audio_gain_err = std::max({
                std::abs(static_cast<double>(ares->attenuation - ref_audio_res->attenuation)),
                std::abs(static_cast<double>(ares->left_gain - ref_audio_res->left_gain)),
                std::abs(static_cast<double>(ares->right_gain - ref_audio_res->right_gain))
            });

            auto nres = run_network_at(dist_m);
            if (!nres) return emit_error("network_error", nres.error().message, 1);
            dr.network_pos_err_m = *nres;

            if (dr.physics_pos_err_m >= 1e-4 || dr.raycast_err_m >= 1e-4 || dr.cc_err_m >= 1e-4) {
                dr.passed = false;
                failures.push_back(std::format("Physics precision drift at {:.1f}m (box={:.6f}m, ray={:.6f}m, cc={:.6f}m)",
                                               dist_m, dr.physics_pos_err_m, dr.raycast_err_m, dr.cc_err_m));
            }
            if (dr.audio_gain_err >= 1e-5) {
                dr.passed = false;
                failures.push_back(std::format("Audio spatial parity drift at {:.1f}m (err={:.8f})",
                                               dist_m, dr.audio_gain_err));
            }
            if (dr.network_pos_err_m >= 5e-4) {
                dr.passed = false;
                failures.push_back(std::format("Network LWC precision drift at {:.1f}m (err={:.6f}m)",
                                               dist_m, dr.network_pos_err_m));
            }

            if (have_ref_img) {
                stratum::test::PpmImage dist_img{};
                if (auto st = render_distance_image(dist_m, dist_img); !st) {
                    return emit_error("render_error", st.error().message, 1);
                }
                const stratum::test::ImageCompareMetrics cm = stratum::test::compare_images(dist_img, ref_img);
                dr.render_checked = true;
                dr.render_exact = (cm.mse == 0.0);
                dr.render_psnr_db = std::isfinite(cm.psnr_db) ? cm.psnr_db : 120.0;
                dr.render_ssim = cm.ssim;
                if (!cm.dimensions_match || dr.render_psnr_db < 45.0 || dr.render_ssim < 0.995) {
                    dr.passed = false;
                    failures.push_back(std::format("Render parity failed at {:.1f}m (PSNR={:.2f}dB, SSIM={:.5f})",
                                                   dist_m, dr.render_psnr_db, dr.render_ssim));
                }
            }
            results.push_back(dr);
        }

        // DET2 Save/Load bit-exact parity at max_dist_m across 30/60/120/240 FPS
        {
            const double save_dist = std::max(max_dist_m, 100000.0);
            stratum::runtime::SimulationSession base_sess;
            stratum::runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.enable_scripts = false;
            scfg.enable_ui = false;
            scfg.rng_seed = 16099ULL;
            if (auto st = base_sess.init(scfg); !st) {
                base_sess.shutdown();
                return emit_error("det2_error", st.error().message, 1);
            }
            const stratum::WorldCoord3 save_origin{save_dist, 512.0, -save_dist};
            if (auto rst = base_sess.rebase_world_origin(save_origin); !rst) {
                base_sess.shutdown();
                return emit_error("det2_error", rst.error().message, 1);
            }
            auto& w = base_sess.world();
            const stratum::ecs::Entity box = w.create_entity();
            stratum::ecs::NameComponent nc{};
            nc.set_name("Det2Box");
            w.add_component(box, nc);
            w.add_component(box, stratum::ecs::PersistentIdComponent{16ULL, 100ULL});
            stratum::ecs::TransformComponent tf{};
            tf.position = stratum::Float3{1.5f, 6.0f, -2.5f};
            w.add_component(box, tf);
            stratum::ecs::RigidBodyDescComponent rb{};
            rb.type = stratum::ecs::BodyType::Dynamic;
            rb.mass = 1.5f;
            rb.linear_velocity = stratum::Float3{0.75f, 1.0f, -0.5f};
            w.add_component(box, rb);
            stratum::ecs::ColliderDescComponent col{};
            col.shape = stratum::ecs::ShapeType::Box;
            col.half_extents = stratum::Float3{0.5f, 0.5f, 0.5f};
            w.add_component(box, col);
            base_sess.set_has_scene(true);
            stratum::ecs::propagate_transforms(w);
            base_sess.physics().sync_from_ecs(w);
            if (auto st = base_sess.step_exact_ticks(20u); !st) {
                base_sess.shutdown();
                return emit_error("det2_error", st.error().message, 1);
            }

            auto cap_res = base_sess.capture_save_data();
            if (!cap_res) {
                base_sess.shutdown();
                return emit_error("det2_error", cap_res.error().message, 1);
            }
            auto bin_res = stratum::scene::serialize_save_binary(*cap_res);
            if (!bin_res) {
                base_sess.shutdown();
                return emit_error("det2_error", bin_res.error().message, 1);
            }
            auto dec_res = stratum::scene::deserialize_save_binary(*bin_res);
            if (!dec_res) {
                base_sess.shutdown();
                return emit_error("det2_error", dec_res.error().message, 1);
            }

            if (auto st = base_sess.step_exact_ticks(40u); !st) {
                base_sess.shutdown();
                return emit_error("det2_error", st.error().message, 1);
            }
            const uint64_t expected_hash = base_sess.compute_simulation_state_hash();
            const stratum::WorldOriginState expected_origin = base_sess.world_origin();
            base_sess.shutdown();

            const uint32_t fps_list[4] = {30u, 60u, 120u, 240u};
            for (uint32_t fps : fps_list) {
                stratum::runtime::SimulationSession rsess;
                if (auto st = rsess.init(scfg); !st) {
                    rsess.shutdown();
                    return emit_error("det2_error", st.error().message, 1);
                }
                rsess.set_has_scene(true);
                if (auto ast = rsess.apply_save_data(*dec_res); !ast) {
                    rsess.shutdown();
                    return emit_error("det2_error", ast.error().message, 1);
                }
                const float frame_dt = 1.0f / static_cast<float>(fps);
                rsess.set_target_tick(60u);
                uint32_t guard = 0u;
                while (!rsess.target_tick_reached() && guard < 1000u) {
                    if (auto st = rsess.step_frame_simulation(frame_dt); !st) {
                        rsess.shutdown();
                        return emit_error("det2_error", st.error().message, 1);
                    }
                    ++guard;
                }
                const uint64_t got_hash = rsess.compute_simulation_state_hash();
                const stratum::WorldOriginState got_origin = rsess.world_origin();
                rsess.shutdown();
                if (got_hash != expected_hash || got_origin != expected_origin) {
                    det2_save_parity_ok = false;
                    failures.push_back(std::format("DET2 save/reload mismatch at {} FPS (origin/hash diverged)", fps));
                }
            }
        }

#if !defined(STRATUM_NO_VULKAN)
        // Vulkan NextGen TAA + Velocity buffer mid-run rebase zero-velocity-spike check
        if (backend == "vulkan" && run_gpu) {
            auto run_taa_rebase_pass = [&](bool do_rebase,
                                           std::vector<float>& out_vel,
                                           stratum::test::PpmImage& out_img) -> stratum::Status {
                stratum::runtime::SimulationSession sess;
                stratum::runtime::SimulationSessionConfig scfg{};
                scfg.enable_audio = false;
                scfg.enable_scripts = false;
                scfg.enable_ui = false;
                if (auto st = sess.init(scfg); !st) return st;

                build_lwc_render_scene(sess.world(), sess.assets(), 0.0, false);
                sess.set_has_scene(true);

                stratum::render::Renderer renderer;
                stratum::render::RendererConfig rcfg = stratum::render::RendererConfig::nextgen_defaults();
                rcfg.headless = true;
                rcfg.width = width;
                rcfg.height = height;
                rcfg.enable_validation = true;
                rcfg.require_validation = sync_validation;
                rcfg.enable_sync_validation = sync_validation;
                if (auto st = renderer.init(rcfg); !st) {
                    sess.shutdown();
                    return st;
                }
                sess.set_origin_rebase_observer([&renderer](const stratum::WorldOriginRebaseEvent& ev) {
                    renderer.notify_world_origin_rebased(ev.local_shift);
                });

                for (uint32_t f = 0u; f < 4u; ++f) {
                    if (do_rebase && f == 2u) {
                        if (auto rst = sess.rebase_world_origin(stratum::WorldCoord3{512.0, 0.0, -512.0}); !rst) {
                            renderer.shutdown();
                            sess.shutdown();
                            return std::unexpected(rst.error());
                        }
                    }
                    if (auto st = renderer.render_world(sess.world(), sess.assets()); !st) {
                        renderer.shutdown();
                        sess.shutdown();
                        return std::unexpected(st.error());
                    }
                    if (f == 2u) {
                        uint32_t vw = 0u, vh = 0u;
                        if (auto vst = renderer.readback_velocity_rg32f(out_vel, vw, vh); !vst) {
                            renderer.shutdown();
                            sess.shutdown();
                            return vst;
                        }
                    }
                }
                std::vector<uint8_t> rgba;
                uint32_t rw = 0u, rh = 0u;
                auto rst = renderer.readback_ldr_rgba8(rgba, rw, rh);
                vk_validation_errors += renderer.context().validation_error_count();
                renderer.shutdown();
                sess.shutdown();
                if (!rst) return rst;
                out_img = rgba8_to_ppm(rgba, rw, rh);
                return {};
            };

            std::vector<float> vel_base;
            std::vector<float> vel_rebased;
            stratum::test::PpmImage img_base{};
            stratum::test::PpmImage img_rebased{};
            if (auto st = run_taa_rebase_pass(false, vel_base, img_base); !st) {
                return emit_error("render_error", st.error().message, 1);
            }
            if (auto st = run_taa_rebase_pass(true, vel_rebased, img_rebased); !st) {
                return emit_error("render_error", st.error().message, 1);
            }
            rebase_velocity_checked = true;
            if (vel_base.size() != vel_rebased.size() || vel_base.empty()) {
                rebase_velocity_ok = false;
                failures.push_back("Velocity buffer dimensions mismatched across rebase");
            } else {
                double max_vdiff = 0.0;
                for (size_t k = 0u; k < vel_base.size(); ++k) {
                    const double d = std::abs(static_cast<double>(vel_rebased[k] - vel_base[k]));
                    if (d > max_vdiff) max_vdiff = d;
                }
                rebase_velocity_max_diff = max_vdiff;
                const stratum::test::ImageCompareMetrics taa_cm = stratum::test::compare_images(img_rebased, img_base);
                rebase_taa_psnr_db = std::isfinite(taa_cm.psnr_db) ? taa_cm.psnr_db : 120.0;
                rebase_taa_ssim = taa_cm.ssim;
                if (max_vdiff > 1e-3 || rebase_taa_psnr_db < 45.0 || rebase_taa_ssim < 0.995) {
                    rebase_velocity_ok = false;
                    failures.push_back(std::format("Rebase velocity/TAA parity failed (vel_diff={:.6f}, PSNR={:.2f}dB, SSIM={:.5f})",
                                                   max_vdiff, rebase_taa_psnr_db, rebase_taa_ssim));
                }
            }
        }
#endif
        (void)has_zero_ref;
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0ULL) {
        failures.push_back("Memory leak detected after validate-lwc: " + std::to_string(live_bytes) + " live bytes");
    }
    if (vk_validation_errors > 0ULL) {
        failures.push_back("Vulkan validation errors detected: " + std::to_string(vk_validation_errors));
    }

    const bool all_passed = failures.empty() && det2_save_parity_ok && rebase_velocity_ok &&
                            live_bytes == 0ULL && vk_validation_errors == 0ULL;

    if (json_out) {
        stratum::scene::JsonValue root = stratum::scene::JsonValue::make_object();
        root.set("ok", all_passed);
        root.set("passed", all_passed);
        root.set("command", "validate-lwc");
        root.set("backend", backend);
        root.set("gpu_enabled", run_gpu);
        root.set("det2_save_parity_ok", det2_save_parity_ok);
        root.set("rebase_velocity_checked", rebase_velocity_checked);
        root.set("rebase_velocity_ok", rebase_velocity_ok);
        root.set("rebase_velocity_max_diff", rebase_velocity_max_diff);
        root.set("rebase_taa_psnr_db", rebase_taa_psnr_db);
        root.set("rebase_taa_ssim", rebase_taa_ssim);
        root.set("vk_validation_errors", vk_validation_errors);
        root.set("live_bytes", live_bytes);

        stratum::scene::JsonValue jdists = stratum::scene::JsonValue::make_array();
        for (const DistanceResult& dr : results) {
            stratum::scene::JsonValue jd = stratum::scene::JsonValue::make_object();
            jd.set("distance_m", dr.distance_m);
            jd.set("float32_ulp_m", dr.float32_ulp_m);
            jd.set("float64_ulp_m", dr.float64_ulp_m);
            jd.set("physics_pos_err_m", dr.physics_pos_err_m);
            jd.set("raycast_err_m", dr.raycast_err_m);
            jd.set("cc_err_m", dr.cc_err_m);
            jd.set("audio_gain_err", dr.audio_gain_err);
            jd.set("network_pos_err_m", dr.network_pos_err_m);
            jd.set("render_checked", dr.render_checked);
            jd.set("render_psnr_db", dr.render_psnr_db);
            jd.set("render_ssim", dr.render_ssim);
            jd.set("render_exact", dr.render_exact);
            jd.set("passed", dr.passed);
            jdists.push_back(std::move(jd));
        }
        root.set("distances", std::move(jdists));

        stratum::scene::JsonValue jfails = stratum::scene::JsonValue::make_array();
        for (const std::string& f : failures) {
            jfails.push_back(f);
        }
        root.set("failures", std::move(jfails));

        const std::string txt = stratum::scene::dump_json(root, 2);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    } else {
        std::printf("Stratum Large-World Coordinate Validation [%s] -> %s\n",
                    backend.c_str(), all_passed ? "PASS" : "FAIL");
        for (const DistanceResult& dr : results) {
            std::printf("  d=%.0fm: f32_ulp=%.6fm phys=%.2e ray=%.2e cc=%.2e audio=%.2e net=%.2em",
                        dr.distance_m, dr.float32_ulp_m, dr.physics_pos_err_m,
                        dr.raycast_err_m, dr.cc_err_m, dr.audio_gain_err, dr.network_pos_err_m);
            if (dr.render_checked) {
                std::printf(" render(PSNR=%.2fdB SSIM=%.5f)", dr.render_psnr_db, dr.render_ssim);
            }
            std::printf(" [%s]\n", dr.passed ? "PASS" : "FAIL");
        }
        if (rebase_velocity_checked) {
            std::printf("  Mid-run TAA rebase: vel_max_diff=%.6f PSNR=%.2fdB SSIM=%.5f [%s]\n",
                        rebase_velocity_max_diff, rebase_taa_psnr_db, rebase_taa_ssim,
                        rebase_velocity_ok ? "PASS" : "FAIL");
        }
        std::printf("  DET2 save/reload parity: %s | VVL errors: %llu | live_bytes: %llu\n",
                    det2_save_parity_ok ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(vk_validation_errors),
                    static_cast<unsigned long long>(live_bytes));
        for (const std::string& f : failures) {
            std::fprintf(stderr, "  FAIL: %s\n", f.c_str());
        }
    }

    return all_passed ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    stratum::core::ScopedCrashReporter crash_guard{};
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    if (argc < 2) {
        print_root_usage(stderr, argv0);
        return 1;
    }

    // Parse any global leading `--plugin <path>` flags before the subcommand
    std::vector<std::filesystem::path> global_plugins;
    std::vector<char*> filtered_argv;
    filtered_argv.reserve(static_cast<size_t>(argc));
    filtered_argv.push_back(argv[0]);
    int idx = 1;
    while (idx < argc) {
        const std::string_view a(argv[idx]);
        if (a == "--plugin") {
            if (idx + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --plugin\n");
                return 2;
            }
            global_plugins.emplace_back(argv[idx + 1]);
            idx += 2;
            continue;
        }
        break;
    }
    while (idx < argc) {
        filtered_argv.push_back(argv[idx++]);
    }
    const int sub_argc = static_cast<int>(filtered_argv.size());
    char** sub_argv = filtered_argv.data();

    if (sub_argc < 2) {
        print_root_usage(stderr, argv0);
        return 1;
    }

    const std::string_view cmd(sub_argv[1]);
    stratum::core::set_crash_breadcrumb(
        stratum::core::CrashBreadcrumbField::LastAction,
        std::string("cli.") + std::string(cmd));
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_root_usage(stdout, argv0);
        return 0;
    }

    if (is_authoring_command(cmd)) {
        bool authoring_json = false;
        for (int i = 2; i < sub_argc; ++i) {
            const std::string_view a(sub_argv[i]);
            if (a == "--json" || a == "--diff-json") {
                authoring_json = true;
                break;
            }
        }
        struct AuthoringLogStderrGuard {
            bool prev = false;
            bool active = false;
            explicit AuthoringLogStderrGuard(bool on)
                : prev(stratum::is_log_stderr_only()), active(on) {
                if (active) stratum::set_log_stderr_only(true);
            }
            ~AuthoringLogStderrGuard() noexcept {
                if (active) stratum::set_log_stderr_only(prev);
            }
        } authoring_log_guard{authoring_json};

        std::vector<std::filesystem::path> authoring_plugins = global_plugins;
        if (cmd == "build" || cmd == "package") {
            std::filesystem::path build_scene_path;
            for (int i = 2; i < sub_argc; ++i) {
                const std::string_view a(sub_argv[i]);
                if (a == "--plugin" && i + 1 < sub_argc) {
                    authoring_plugins.emplace_back(sub_argv[++i]);
                } else if (a == "--out" || a == "--cache" || a == "--cache-dir" || a == "--compress" ||
                           a == "--target" || a == "--runtime-bin" || a == "--shader-dir" || a == "--scene") {
                    ++i;
                } else if (!a.starts_with("-") && build_scene_path.empty()) {
                    build_scene_path = a;
                }
            }
            if (authoring_plugins.empty() && !build_scene_path.empty()) {
                authoring_plugins = discover_soak_project_plugins(build_scene_path);
            }
        } else if (cmd == "cook") {
            for (int i = 2; i < sub_argc; ++i) {
                const std::string_view a(sub_argv[i]);
                if (a == "--plugin" && i + 1 < sub_argc) {
                    authoring_plugins.emplace_back(sub_argv[++i]);
                } else if (a == "--project" || a == "--scene" || a == "--out" ||
                           a == "--cache-dir" || a == "--cache" ||
                           a == "--reverse-deps" || a == "--compress" || a == "--compression") {
                    ++i;
                }
            }
        }
        if (authoring_plugins.empty()) {
            return stratum::cli::run_authoring_cli(sub_argc, sub_argv);
        }
        int rc = 1;
        {
            stratum::plugin::PluginManager pm;
            for (const std::filesystem::path& pp : authoring_plugins) {
                if (auto pres = pm.load_plugin(pp); !pres) {
                    std::fprintf(stderr, "Failed loading plugin '%s': %s\n",
                                 pp.string().c_str(), pres.error().message.c_str());
                    pm.unload_all();
                    return 1;
                }
            }
            rc = stratum::cli::run_authoring_cli(sub_argc, sub_argv);
            pm.unload_all();
        }
        const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
        if (live_bytes != 0ULL) {
            std::fprintf(stderr, "Memory leak detected after authoring CLI with plugins: %llu bytes live\n",
                         static_cast<unsigned long long>(live_bytes));
            return 1;
        }
        return rc;
    }

    if (cmd == "run") {
        return cmd_run_scene(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "info") {
        return cmd_info(sub_argc, sub_argv);
    }

    if (cmd == "editor") {
        return cmd_editor(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "render-sequence") {
        return cmd_render_sequence(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "material-debug") {
        return cmd_material_debug(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "frame-capture") {
        return cmd_frame_capture(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "bench") {
        return cmd_bench(sub_argc, sub_argv);
    }

    if (cmd == "soak") {
        return cmd_soak(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "visual-test") {
        return cmd_visual_test(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "validate-render") {
        return cmd_validate_render(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "validate-lwc") {
        return cmd_validate_lwc(sub_argc, sub_argv);
    }

    if (cmd == "prewarm-cache") {
        return cmd_prewarm_cache(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "mcp") {
        return cmd_mcp(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "tool") {
        return cmd_tool(sub_argc, sub_argv, global_plugins);
    }

    if (cmd == "server") {
        return cmd_server(sub_argc, sub_argv);
    }

    if (cmd == "net-test") {
        return cmd_net_test(sub_argc, sub_argv);
    }

    if (cmd == "crash-dump") {
        return cmd_crash_dump(sub_argc, sub_argv);
    }

    if (cmd == "recover") {
        return cmd_recover(sub_argc, sub_argv);
    }

    if (cmd == "pcg-generate") {
        return cmd_pcg_generate(sub_argc, sub_argv);
    }

    if (cmd == "collab") {
        return cmd_collab(sub_argc, sub_argv);
    }

    if (cmd == "vfx-inspect") {
        return cmd_vfx_inspect(sub_argc, sub_argv);
    }

    if (cmd == "debug-trace") {
        return cmd_debug_trace(sub_argc, sub_argv);
    }

    if (!global_plugins.empty()) {
        int rc = 1;
        {
            stratum::plugin::PluginManager pm;
            for (const std::filesystem::path& pp : global_plugins) {
                if (auto pres = pm.load_plugin(pp); !pres) {
                    std::fprintf(stderr, "Failed loading plugin '%s': %s\n",
                                 pp.string().c_str(), pres.error().message.c_str());
                    pm.unload_all();
                    return 1;
                }
            }
            if (pm.has_cli_command(cmd)) {
                std::vector<std::string> cmd_args;
                for (int i = 2; i < sub_argc; ++i) {
                    cmd_args.emplace_back(sub_argv[i]);
                }
                auto cres = pm.run_cli_command(cmd, cmd_args);
                if (!cres) {
                    std::fprintf(stderr, "Plugin command '%.*s' failed: %s\n",
                                 static_cast<int>(cmd.size()), cmd.data(),
                                 cres.error().message.c_str());
                    rc = 1;
                } else {
                    rc = static_cast<int>(*cres);
                }
                pm.unload_all();
                const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
                if (live_bytes != 0ULL) {
                    std::fprintf(stderr, "Memory leak detected after plugin CLI command: %llu bytes live\n",
                                 static_cast<unsigned long long>(live_bytes));
                    return 1;
                }
                return rc;
            }
            pm.unload_all();
        }
    }

    std::fprintf(stderr, "Unknown command: %.*s\n", static_cast<int>(cmd.size()), cmd.data());
    print_root_usage(stderr, argv0);
    return 1;
}
