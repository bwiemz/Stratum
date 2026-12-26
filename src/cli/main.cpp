#include "stratum/bench/benchmark_suite.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/runtime/engine_runtime.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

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
        "  assets <scan|list|deps|reimport> ...   Manage asset UUIDs, .stmeta sidecars, and dependency graph\n"
        "  cook <scene.stscene> [--cache <dir>]   Incrementally cook scene assets into cache\n"
        "  build <scene.stscene> [--out <dir>] [--compress none|bc1|bc3|bc5]\n"
        "                                         Build relocatable standalone bundle with cooked assets\n\n"
        "Runtime, Editor & Benchmark Commands:\n"
        "  run <scene.stscene> [options]          Load, simulate, and render a .stscene\n"
        "      [--headless] [--frames N] [--dump-ppm <path>] [--width W] [--height H] [--nextgen]\n"
        "  editor [scene.stscene] [options]       Launch visual Vulkan+SDL3 scene editor\n"
        "      [--headless] [--frames N] [--dump-ppm <path>] [--width W] [--height H] [--nextgen]\n"
        "  bench [options]                        Run in-process engine benchmarks\n"
        "      [--scene empty|dense|physics|nextgen|all] [--frames N] [--warmup W]\n"
        "      [--width W] [--height H] [--json <path>]\n\n"
        "Options:\n"
        "  -h, --help                             Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_run_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s run <scene.stscene> [options]\n"
        "  --headless          Run offscreen without a display server (default 60 frames)\n"
        "  --frames <N>        Number of simulation/render frames to execute\n"
        "  --dump-ppm <path>   Write final rendered frame to a binary P6 PPM file\n"
        "  --width <W>         Render width in pixels (default 1280)\n"
        "  --height <H>        Render height in pixels (default 720)\n"
        "  --nextgen           Enable Next-Gen rendering (bindless PBR, meshlets, GI, SSAO, bloom, TAA)\n"
        "  -h, --help          Show this help message\n",
        static_cast<int>(argv0.size()), argv0.data());
}

void print_editor_usage(FILE* stream, std::string_view argv0) {
    std::fprintf(stream,
        "Usage: %.*s editor [scene.stscene] [options]\n"
        "  --headless          Run offscreen without a display server (default 10 frames)\n"
        "  --frames <N>        Number of editor frames to execute\n"
        "  --dump-ppm <path>   Write final editor frame to a binary P6 PPM file\n"
        "  --width <W>         Window/render width in pixels (default 1280)\n"
        "  --height <H>        Window/render height in pixels (default 720)\n"
        "  --nextgen           Enable Next-Gen rendering inside the editor viewport\n"
        "  -h, --help          Show this help message\n",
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
        "  --json <path>                               Write JSON benchmark report to <path>\n"
        "  -h, --help                                  Show this help message\n",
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

bool is_authoring_command(std::string_view cmd) noexcept {
    return cmd == "init" || cmd == "inspect" || cmd == "add" ||
           cmd == "set" || cmd == "remove" || cmd == "validate" ||
           cmd == "build" || cmd == "cook" || cmd == "assets";
}

int cmd_run_scene(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path scene_path;
    bool headless = false;
    bool frames_specified = false;
    bool nextgen = false;
    uint32_t frames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::filesystem::path dump_ppm_path;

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

    if (headless && !frames_specified) {
        frames = 60;
    }
    const bool has_frame_limit = headless || frames_specified;

    int exit_code = 0;
    uint32_t entity_count = 0;
    uint32_t executed_frames = 0;
    double avg_frame_ms = 0.0;
    double gpu_ms = 0.0;
    double vram_mb = 0.0;
    std::string scene_name;

    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = headless;
        cfg.enable_renderer = true;
        cfg.width = width;
        cfg.height = height;
        cfg.resizable = true;
        cfg.enable_validation = false;
        cfg.nextgen = nextgen;
        cfg.enable_audio = false; // auto-enabled if scene has audio or script bindings
        cfg.enable_animation = true;
        cfg.enable_scripts = true;
        cfg.quit_on_escape = true;
        cfg.max_frames = has_frame_limit ? frames : 0u;
        cfg.scene_path = scene_path;

        if (auto st = rt.init(cfg); !st) {
            std::fprintf(stderr, "Failed to run scene '%s': %s\n",
                         scene_path.string().c_str(), st.error().message.c_str());
            return 1;
        }

        scene_name = rt.scene_doc().name;
        entity_count = static_cast<uint32_t>(rt.entity_map().entities.size());

        const auto loop_start = std::chrono::steady_clock::now();
        if (!has_frame_limit || frames > 0) {
            if (auto st = rt.run(); !st) {
                std::fprintf(stderr, "Runtime execution failed: %s\n", st.error().message.c_str());
                exit_code = 1;
            }
        }
        const auto loop_end = std::chrono::steady_clock::now();

        executed_frames = static_cast<uint32_t>(rt.clock().render_frame());
        const double total_ms = std::chrono::duration<double, std::milli>(loop_end - loop_start).count();
        avg_frame_ms = executed_frames > 0 ? (total_ms / static_cast<double>(executed_frames)) : 0.0;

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

            const stratum::rhi::VramStats vstats = rt.renderer().vram_stats();
            vram_mb = static_cast<double>(vstats.tracked_used_bytes) / (1024.0 * 1024.0);
        }

        rt.shutdown();
    }

    const uint64_t live_bytes = stratum::MemoryTracker::total_live_bytes();
    if (live_bytes != 0) {
        std::fprintf(stderr, "Memory leak detected after teardown: %llu live bytes remaining\n",
                     static_cast<unsigned long long>(live_bytes));
        exit_code = 1;
    }

    if (exit_code == 0) {
        std::printf("Scene '%s' | entities=%u | frames=%u | avg_ms=%.3f | gpu_ms=%.3f | vram=%.2f MiB | live_bytes=%llu\n",
                    scene_name.c_str(),
                    entity_count,
                    executed_frames,
                    avg_frame_ms,
                    gpu_ms,
                    vram_mb,
                    static_cast<unsigned long long>(live_bytes));
    }

    return exit_code;
}

int cmd_editor(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    std::filesystem::path scene_path;
    bool headless = false;
    bool frames_specified = false;
    bool nextgen = false;
    uint32_t frames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::filesystem::path dump_ppm_path;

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
        } else if (arg == "--nextgen") {
            nextgen = true;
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
        ecfg.nextgen_rendering = nextgen;
        ecfg.poll_disk = !scene_path.empty();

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
            print_bench_usage(stdout, argv0);
            return 0;
        } else if (arg == "--scene") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cfg.scene = v;
        } else if (arg == "--frames") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.frames) || cfg.frames == 0) {
                std::fprintf(stderr, "Invalid --frames value\n");
                return 2;
            }
        } else if (arg == "--warmup") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.warmup)) {
                std::fprintf(stderr, "Invalid --warmup value\n");
                return 2;
            }
        } else if (arg == "--width") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.width) || cfg.width == 0) {
                std::fprintf(stderr, "Invalid --width value\n");
                return 2;
            }
        } else if (arg == "--height") {
            const char* v = need_val(arg);
            if (!v || !parse_u32(v, cfg.height) || cfg.height == 0) {
                std::fprintf(stderr, "Invalid --height value\n");
                return 2;
            }
        } else if (arg == "--json") {
            const char* v = need_val(arg);
            if (!v) return 2;
            json_path = v;
        } else {
            std::fprintf(stderr, "Unknown option for bench: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            print_bench_usage(stderr, argv0);
            return 2;
        }
    }

    auto res = stratum::bench::run_benchmarks(cfg);
    if (!res) {
        std::fprintf(stderr, "Benchmark failed: %s\n", res.error().message.c_str());
        return 1;
    }

    const std::string summary = stratum::bench::format_bench_summary(*res);
    std::fwrite(summary.data(), 1, summary.size(), stdout);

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
        const std::string json_str = stratum::bench::format_bench_json(*res);
        ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
        if (!ofs.good()) {
            std::fprintf(stderr, "Failed writing JSON output: %s\n",
                         json_path.string().c_str());
            return 1;
        }
        std::printf("Wrote JSON benchmark report to: %s\n", json_path.string().c_str());
    }

    if (!res->all_teardowns_clean) {
        std::fprintf(stderr, "Memory leak detected after benchmark teardown!\n");
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view argv0 = argc > 0 ? std::string_view(argv[0]) : std::string_view("stratum");
    if (argc < 2) {
        print_root_usage(stderr, argv0);
        return 1;
    }

    const std::string_view cmd(argv[1]);
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_root_usage(stdout, argv0);
        return 0;
    }

    if (is_authoring_command(cmd)) {
        return stratum::cli::run_authoring_cli(argc, argv);
    }

    if (cmd == "run") {
        return cmd_run_scene(argc, argv);
    }

    if (cmd == "editor") {
        return cmd_editor(argc, argv);
    }

    if (cmd == "bench") {
        return cmd_bench(argc, argv);
    }

    std::fprintf(stderr, "Unknown command: %.*s\n", static_cast<int>(cmd.size()), cmd.data());
    print_root_usage(stderr, argv0);
    return 1;
}
