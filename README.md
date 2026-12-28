# Stratum

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: C++23](https://img.shields.io/badge/C%2B%2B-23-00599C.svg)](CMakeLists.txt)
[![Graphics: Vulkan 1.3/1.4](https://img.shields.io/badge/Vulkan-1.3%2F1.4-AC162C.svg)](include/stratum/rhi/vk_abi.hpp)

**Stratum** is an open-source, MIT-licensed 3D game engine written from scratch in modern **C++23** and **Vulkan 1.3/1.4** (`GLSL 460` -> `SPIR-V`), engineered for production 3D game development with minimal runtime overhead, zero-leak deterministic memory accounting (`MemoryTracker::total_live_bytes() == 0`), and first-class workflows for both **human developers** and **AI coding agents**.

---

## Engine Capabilities (P0 – P3 Complete + Production Engineering Ranks 1–17)

- **Core, Memory, Profiling & Crash Diagnostics (`stratum_core`)**: Explicit `ArenaAllocator`, `LinearFrameAllocator`, and `FixedPoolAllocator` with atomic per-tag `MemoryTracker` accounting, AVX2/FMA SIMD math, lock-free Chase-Lev work-stealing `JobSystem`, cross-platform OS/platform capability abstraction (`Linux`, `Windows`, `macOS`, `Android`, `iOS`, `WebAssembly`), lock-free hierarchical CPU + Vulkan GPU profiler exporting Perfetto/Chrome Trace JSON (`--profile-trace`), and async-signal-safe crash reporting & diagnostic snapshots (`stratum crash-dump`, atomic `.stcrash.json` with lock-free log ring buffer, breadcrumbs, stack trace, RSS, and `MemoryTracker` breakdown).
- **16 KiB SoA Archetype ECS, Parallel Scheduler, Reflection & Canonical Runtime (`stratum_ecs`, `stratum_runtime_cpu`, `stratum_runtime`)**: Cache-resident `16,384`-byte SoA chunks, persistent v2 `EntityId`s, declarative component property reflection (`TypeRegistry` driving Editor Inspector, JSON serialization, MCP `schema.components`, and plugin components), dependency-aware parallel ECS `SystemScheduler` (access-conflict DAG, parallel wave dispatch via `JobSystem`, Graphviz DOT export), canonical pure-CPU `SimulationSession` delivering bit-exact 3-way simulation parity across Standalone `EngineRuntime`, Editor Play mode, and MCP `runtime.step`, strict 100%-checkpoint deterministic `.streplay` verification across 30/60/120 FPS, and transactional `.stsave`/`.stsave.json` save restoration with atomic writes, CRC32 validation, `.bak` fallback, and rollback on mid-restore faults.
- **Next-Gen GPU-Driven Vulkan 1.3/1.4 Renderer, Pipeline/Shader Caches & Multi-Backend RHI (`stratum_render`, `stratum_rhi_core`)**:
  - Dynamic `libvulkan` loader, cached `RenderGraph` with dead-pass culling & memory aliasing, persistent `STPC` `VkPipelineCache` & `STSC` content-addressed `ShaderCache` (zero `VK_NULL_HANDLE` pipelines, hardware/UUID validation, corrupt self-healing), 4-cascade CSM sun shadows, clustered point/spot/area lights with local shadow atlas, PBR extensions (clearcoat, sheen, subsurface, alpha-mask, sorted alpha-blend), GPU compute particles with `OnDeath`/`OnCollision` sub-emitters & ribbons, CDLOD 4-layer splatmap terrain, and Bridson Poisson-disk wind-animated instanced foliage.
  - **P3 Next-Gen Rendering**: Geometry-Aware Voxel-Card **Dynamic Diffuse GI (DDGI)** upgraded to **Hardware RT-DDGI**; **Virtualized Geometry** hierarchical cluster DAG with `VK_EXT_mesh_shader` + Hi-Z occlusion culling; **8K Sparse-Page Virtual Texturing** inside a strict `<= 16 MiB` physical tile atlas; **Hardware Ray Tracing** (`VK_KHR_acceleration_structure`, dynamic BLAS refits, Vogel-disk RT soft shadows, `vkCmdTraceRaysKHR` SBT off-screen reflections); **Temporal Upscaling** (`NativeTSR+RCAS`, live `libnvidia-ngx.so.1` DLSS probe, FSR & plugin upscalers); **XPBD GPU Cloth & Marschner Hair** with skeletal bone pinning & capsule collision; and **Hillaire 2020 Sky-Atmosphere LUTs & Multi-Scattering Volumetric Clouds** with cloud shadows & `.stseq` atmosphere tracks.
  - **Multi-Backend RHI & Cross-Shader Compiler (`stratum_rhi_core`)**: Zero-dependency pure-CPU SPIR-V reflector & emitter (`GLSL 460`, `HLSL SM 6.0`, `MSL 2.3`, `WGSL`), live **OpenGL 4.6 Core / EGL 1.5 Surfaceless** backend (dynamic `dlopen`, 0 link-time GL/EGL deps), **CPU Software PBR Rasterizer** (works in `cpu-only-release` and WebAssembly with zero GPU), plus OS-guarded **Direct3D 12** & **Apple Metal** backends (`--backend auto|vulkan|opengl|software`).
- **3D Physics, Navigation & AI (`stratum_physics`, `stratum_nav`, `stratum_ai`)**: Dynamic SAH BVH, SAT Box-Box & GJK/EPA convex narrowphase, sleeping islands, swept capsule `CharacterController` (stairs, slopes, moving platforms, non-blocking triggers), continuous collision detection (CCD), constraints/joints (`Fixed`, `Distance`, `Hinge`, `BallSocket`, `Slider`), collision layers/masks, tiled `NavMesh` + `OffMeshLink` + dynamic carved `NavObstacle` + `CrowdManager` RVO/ORCA avoidance, and `.stbt` Behavior Trees + Sight (LOS raycast) & Hearing `PerceptionSystem`.
- **Animation, Audio, UI, Visual Blueprints & Large-Scale Multiplayer (`stratum_animation`, `stratum_audio`, `stratum_ui`, `stratum_scripting`, `stratum_network`)**: Binary `.glb`/glTF 2.0 skeleton/clip/morph import, `.stanim` Visual Animation Graphs (state machines, 2D blendspaces, masked additive layers, 2-bone & FABRIK IK, root motion, `AnimEvent`s), GPU compute skinning & morph targets, 48 kHz spatial 3D audio mixer, retained SDF-text `UiContext` (flex layout, nine-slice, controller navigation, unscaled pause tweens), native `.so`/`.stscript` + **`.stbp` Visual Gameplay Blueprints** (typed DAG compiler -> `ScriptVm`, live breakpoints/watch debugger, `[Blueprint]` Editor panel), and **Large-Scale Multiplayer Infrastructure** (`stratum server`: multi-tier interest LODs, spatial shard handoffs with 0 dropped ticks, 100ms RTT lag compensation, matchmaking/sessions, and strict per-client kbps budgets).
- **Assets, Residency Budgets, Concurrent Scene Authoring, Visual Editor & Standalone Deployment (`stratum_assets`, `stratum_scene`, `stratum_editor`)**: `.stmeta` UUIDs (`asset://`), incremental `AssetCooker` with BC1/BC3/BC5 compression, `AssetResidencyManager` CPU/GPU LRU streaming budgets with deferred eviction, revisioned atomic CAS scene saving with 3-way merge & conflict detection, nested/variant `.stprefab`s, `.stmat` Visual Material Graph (`GLSL` -> `SPIR-V`), `.stseq` Cinematic Timeline Sequencer (including `atmosphere_track`), `.stpartition` asynchronous `WorldStreamer` with HLOD swaps & entity cell migration, relocatable `cmake --install` SDK + `stratum build --deploy --target all` + 4-stage `stratum deploy verify --relocate` (SHA-256/FNV-1a64 checksums, cross-platform launchers `run.sh`/`run.bat`/`run.command`, ELF RPATH/`ldd` & plugin ABI checks, isolated relocated smoke launch), and native Vulkan+SDL3 `EditorApp` (`stratum editor`) with reflection-driven Inspector, Undo/Redo, multi-select, isolated Play/Stop, `[Blueprint]` editor, and advanced debug visualization (`DebugDrawBatch`, 11 `DebugViewMode`s, Scheduler DAG & Entity Watch overlays).
- **AI Authoring MCP Server, Automated Quality Gates & Plugin SDK (`stratum_mcp`, `stratum_plugin`, `stratum_cli`)**: Stdio JSON-RPC 2.0 MCP server (`stratum mcp`, 20 built-in structured tools including `scene.patch` with revision CAS/merge & transactional save rollback, `blueprint.inspect`/`edit`/`compile`, `schema.components`, `diagnostic.snapshot`, and auto-verified `project.package` + dynamic plugin tools), unified `stratum` CLI (works in both GPU and pure-CPU builds) with `soak`, `visual-test`, `crash-dump`, `deploy verify`, `server`, and `info --backends`, and a versioned C11/C++23 `Stratum::PluginAPI` ABI (`STRATUM_PLUGIN_API_VERSION = 1`) with copy-to-temp hot-reload, declarative property reflection, scheduled systems, and 8 extension points. See [`docs/PLUGIN_SDK.md`](docs/PLUGIN_SDK.md).

---

## Same-Host Head-to-Head vs. Base Unreal Engine 5.9

Measured on identical hardware (**AMD Ryzen 7 9800X3D + NVIDIA RTX PRO 4500 Blackwell**, Vulkan SM6, `1280x720`, 60 warmup + 300 timed frames, isolated `/proc/self/status` RSS & external `nvidia-smi` VRAM) against base **Unreal Engine `5.9.0-preview-2`** (`UnrealEditor -game -vulkan -RenderOffScreen`, warm shader cache; Lumen/VSM/TSR disabled on baseline scenes for fair PBR parity). Full methodology, caveats, and literature UE6 targets in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Workload (`1280x720` Vulkan) | Stratum Avg (FPS) | UE 5.9 Avg (FPS) | Speedup | Stratum RSS | UE 5.9 RSS | Stratum VRAM (`nvidia-smi`) | UE 5.9 VRAM (`nvidia-smi`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`empty`** (Matched Baseline PBR) | **0.043 ms** (`23,359`) | 0.870 ms (`1,149`) | **20.33x** | **156.8 MB** | 3,319.3 MB | **55.3 MiB** | 678.0 MiB |
| **`empty`** (UE 5.9 Default Lumen+VSM+TSR) | **0.043 ms** (`23,359`) | 1.206 ms (`829`) | **28.17x** | **156.8 MB** | 3,532.4 MB | **55.3 MiB** | 1,278.3 MiB |
| **`dense`** (`10,081` Individual Components) | **0.687 ms** (`1,456`) | 13.497 ms (`74`) | **19.65x** | **197.0 MB** | 3,608.5 MB | **56.3 MiB** | 750.0 MiB |
| **`dense`** (UE 5.9 Best-Case Batched ISM) | **0.687 ms** (`1,456`) | 1.273 ms (`786`) | **1.85x** | **197.0 MB** | 3,312.8 MB | **56.3 MiB** | 742.0 MiB |
| **`physics`** (`2,048` Chaos Bodies, 60 Hz) | **2.784 ms** (`359`) | 9.333 ms (`107`) | **3.35x** | **165.2 MB** | 3,460.5 MB | **56.7 MiB** | 742.7 MiB |
| **`nextgen`** (Full Stack + Lumen/VSM/TSR) | **0.404 ms** (`2,478`) | 1.701 ms (`588`) | **4.21x** | **161.2 MB** | 3,387.7 MB | **144.2 MiB** | 1,273.0 MiB |

---

## Quick Start

### Build & Run Tests

```bash
git clone https://github.com/bwiemz/Stratum.git
cd Stratum

# Configure & build (Release, warnings-as-errors)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATUM_WERROR=ON
cmake --build build -j

# Run full automated CTest suite (61 GPU suites / 52 CPU-only suites, incl. Aether Citadel completion, SDK relocation, deploy verification & full production E2E)
ctest --test-dir build --output-on-failure
```

CPU-only, Windows MSVC, & sanitizer presets are defined in [`CMakePresets.json`](CMakePresets.json):

```bash
cmake --preset cpu-only-release && cmake --build --preset cpu-only-release && ctest --preset cpu-only-release --output-on-failure
cmake --preset gcc-asan-ubsan   && cmake --build --preset gcc-asan-ubsan   && ctest --preset gcc-asan-ubsan --output-on-failure
cmake --preset clang-asan-ubsan && cmake --build --preset clang-asan-ubsan && ctest --preset clang-asan-ubsan --output-on-failure
cmake --preset gcc-tsan         && cmake --build --preset gcc-tsan         && ctest --preset gcc-tsan --output-on-failure
cmake --preset clang-tsan       && cmake --build --preset clang-tsan       && ctest --preset clang-tsan --output-on-failure
```

### Install Relocatable SDK & Package/Verify Standalone Deployments

Stratum installs a 100% relocatable SDK (`0` hardcoded source/build paths) with public headers, libraries, CMake config, compiled SPIR-V shaders, and `$ORIGIN`-relative CLI binaries, and provides 4-stage standalone deployment verification:

```bash
# Install relocatable SDK to any prefix (can be moved freely after install)
cmake --install build --prefix /opt/stratum-sdk

# Build an external game strictly against the installed/relocated SDK
cmake -S samples/aether_citadel -B build-aether -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/opt/stratum-sdk"
cmake --build build-aether -j

# Package a self-contained cross-platform standalone deployment bundle (SHA-256/FNV-1a64 checksums, shaders, plugins, runtime binary, run.sh/run.bat/run.command)
./build/src/cli/stratum build samples/aether_citadel/scenes/level1_courtyard.stscene \
  --out dist/aether_citadel --deploy --target all

# Verify bundle integrity, launchers, ELF/PE dynamic deps, plugin ABI, and relocated headless smoke launch from an isolated temp directory
./build/src/cli/stratum deploy verify dist/aether_citadel --target all --relocate --smoke-frames 20 --backend vulkan --json
./build/src/cli/stratum deploy verify dist/aether_citadel --target all --relocate --smoke-frames 20 --backend software --json
```

### Build & Play **Aether Citadel: Relic Run — P3 Edition** (`samples/aether_citadel/`)

`samples/aether_citadel/` is a complete standalone external game project built out-of-tree against Stratum via `find_package(Stratum CONFIG REQUIRED)` (linking `Stratum::Engine` plus its own external plugin `aether_game_plugin` linking only `Stratum::PluginAPI`), exercising all engine subsystems simultaneously:

```bash
# Build Aether Citadel out-of-tree against your Stratum build or installed SDK
cmake -S samples/aether_citadel -B build-aether -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build"
cmake --build build-aether -j

# Play interactively (windowed Vulkan + SDL3, full P3 stack)
./build-aether/run.sh --p3-all

# Run deterministic headless full P3 completion gate (DDGI+VGeo+8K VT+RT+Upscale+Cloth/Hair+Clouds+Blueprint+Multiplayer+Save/Reload+Pause -> Victory)
./build-aether/run.sh --headless --p3-all --verify-completion --multiplayer-test --sim-ticks 180 --verify-save-reload --verify-pause-menu --dump-ppm build-aether/victory_p3.ppm

# Run across multiple RHI backends (Vulkan 1.3/1.4, OpenGL 4.6 EGL, or pure-CPU Software rasterizer)
./build-aether/run.sh --headless --frames 15 --backend opengl
./build-aether/run.sh --headless --frames 15 --backend software
```

### Run Samples, Quality Gates, Dedicated Server, Editor, MCP Server & Benchmarks

```bash
# Built-in Citadel feature demo (`stratum_demo` with --p3-all or individual flags) & `orbital_foundry`
./build/samples/stratum_demo/stratum_demo --headless --p3-all --frames 60 --verify-save-reload
./build/samples/orbital_foundry/orbital_foundry --headless --frames 120 --nextgen --dump-ppm build/orbital_foundry.ppm

# Inspect host platform, RHI graphics backends (`vulkan`, `opengl`, `d3d12`, `metal`, `software`), shader paths & cache telemetry
./build/src/cli/stratum info --backends --json

# Golden visual regression + Vulkan synchronization validation gate
./build/src/cli/stratum visual-test --manifest tests/golden/manifest.json --backend vulkan --sync-validation --json -
./build/src/cli/stratum visual-test --manifest tests/golden/manifest.json --backend software --json -

# Long-duration stability, RSS slope & memory leak soak harness
./build/src/cli/stratum soak --scene samples/aether_citadel/scenes/level1_courtyard.stscene --frames 600 --backend vulkan --json -

# Atomic .stcrash.json diagnostic snapshot capture (or controlled fatal signal handler test)
./build/src/cli/stratum crash-dump --out build/diagnostic_snapshot.stcrash.json --reason health_check --json

# Run multi-shard dedicated server loopback simulation
./build/src/cli/stratum server --loopback-bots 16 --shards 4 --ticks 60 --json

# Visual Scene & Blueprint Editor (windowed or --headless; 11 debug views, DebugDraw, Scheduler DAG, Entity Watch)
./build/src/cli/stratum editor samples/aether_citadel/scenes/level1_courtyard.stscene --plugin build-aether/plugins/libaether_game_plugin.so

# Stdio JSON-RPC 2.0 MCP Server (20 built-in tools incl. revision CAS/merge, blueprint.*, schema.components, diagnostic.snapshot, verified project.package) & plugin scaffold
./build/src/cli/stratum mcp --project samples/aether_citadel --scene samples/aether_citadel/scenes/level1_courtyard.stscene --plugin build-aether/plugins/libaether_game_plugin.so
./build/src/cli/stratum plugin new my_game_ext --dir ./plugins

# Performance benchmark suite + automated baseline regression gate
./build/benchmarks/stratum_bench --scene all --frames 300 --json build/bench_results.json --baseline benchmarks/baselines/default_baseline.json
```

---

## Documentation Index

- [`docs/QUICKSTART.md`](docs/QUICKSTART.md) — Step-by-step guide to creating, inspecting, building, and running a Stratum project.
- [`docs/AI_WORKFLOW.md`](docs/AI_WORKFLOW.md) — AI-agent declarative/programmatic authoring, MCP tools, and headless verification.
- [`docs/PLUGIN_SDK.md`](docs/PLUGIN_SDK.md) — Versioned C11/C++23 Plugin & Extension SDK (`Stratum::PluginAPI`), hot-reload, and all 8 extension points.
- [`docs/SCENE_SCHEMA.md`](docs/SCENE_SCHEMA.md) — `.stscene`, `.stprefab`, `.stmat`, `.stanim`, `.stbt`, `.stseq`, and `.stmesh` format reference.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Deep dive into Stratum's C++23 & Vulkan 1.3/1.4 subsystem architecture.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Reproducible benchmark methodology, measured same-host head-to-head vs. base Unreal Engine 5.9, and projected UE6 targets.
- [`docs/USABILITY_RUBRIC.md`](docs/USABILITY_RUBRIC.md) — Structured usability checklist comparing Stratum vs. Unreal Engine 5.9.

---

## Repository Layout

```text
Stratum/
├── CMakeLists.txt               # Root C++23 build & StratumConfig export
├── CMakePresets.json            # Release, Debug, CPU-only, ASan/UBSan, TSan, MSVC presets
├── LICENSE                      # MIT License
├── cmake/                       # StratumShaders.cmake, StratumInstall.cmake & StratumConfig.cmake.in
├── include/stratum/             # Public C++23 headers per subsystem (incl. plugin/plugin_abi.hpp)
├── src/                         # Subsystem implementations + unified GPU/CPU-only stratum CLI
├── shaders/                     # GLSL 460 compute, vertex, fragment, mesh & ray-tracing shaders
├── samples/
│   ├── aether_citadel/          # Standalone external game ("Aether Citadel: Relic Run") + external plugin
│   ├── stratum_demo/            # Built-in Citadel feature integration showcase
│   ├── orbital_foundry/         # Physics + PBR + input sample
│   └── sample_plugin/           # Reference plugin & ABI negative-test plugins
├── benchmarks/                  # Reproducible benchmark suite (stratum_bench) + regression baselines
├── tests/                       # 61 CTest suites (52 CPU-only) incl. visual, soak, SDK relocation, deploy verify & E2E
└── docs/                        # Guides, SDK docs, schema reference, architecture, benchmarks
```

---

## License

Stratum is licensed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.
