# Stratum

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: C++23](https://img.shields.io/badge/C%2B%2B-23-00599C.svg)](CMakeLists.txt)
[![Graphics: Vulkan 1.3/1.4](https://img.shields.io/badge/Vulkan-1.3%2F1.4-AC162C.svg)](include/stratum/rhi/vk_abi.hpp)

**Stratum** is an open-source, MIT-licensed 3D game engine written from scratch in modern **C++23** and **Vulkan 1.3/1.4** (`GLSL 460` -> `SPIR-V`), engineered for production 3D game development with minimal runtime overhead, zero-leak deterministic memory accounting (`MemoryTracker::total_live_bytes() == 0`), and first-class workflows for both **human developers** and **AI coding agents**.

---

## Engine Capabilities (P0 – P3 Complete + Production Engineering + All 20 Roadmap Ranks)

- **Core, Memory, Profiling, Frame Debugger, Perf Budgets, LWC & Crash Diagnostics (`stratum_core`)**: Explicit `ArenaAllocator`, `LinearFrameAllocator`, and `FixedPoolAllocator` with atomic per-tag `MemoryTracker` accounting, AVX2/FMA SIMD math, **Rank 16 Double-Precision Large-World Coordinates (`WorldCoord3`) & Atomic Floating-Origin Rebasing** (zero cell thrashing, zero TAA velocity spikes across multi-kilometer traversal), lock-free Chase-Lev work-stealing `JobSystem`, cross-platform OS/platform capability abstraction (`Linux`, `Windows`, `macOS`, `Android`, `iOS`, `WebAssembly` with multi-touch, gamepad dedup, and HiDPI support), lock-free hierarchical CPU + Vulkan GPU profiler exporting Perfetto/Chrome Trace JSON (`--profile-trace`), integrated **Rank 6** single-frame CPU/GPU Frame Debugger & Live Memory/VRAM Visualizer (`stratum frame-capture`, MCP `profiler.frame_capture` & `memory.snapshot`, Editor `[Frame Debugger]` & `[Memory]`), **Rank 7** hardware-fingerprinted performance regression budgets (`benchmarks/budgets/*.json`, `stratum_bench --check-budget`, `stratum bench --check-budget`, MCP `profiler.capture` headroom telemetry), built-in zero-alloc test RSS watchdog, and async-signal-safe crash reporting & diagnostic snapshots (`stratum crash-dump`, atomic `.stcrash.json`).
- **16 KiB SoA Archetype ECS, Parallel Scheduler, Reflection, Canonical Runtime & AI Gameplay Debugger (`stratum_ecs`, `stratum_runtime_cpu`, `stratum_runtime`)**: Cache-resident `16,384`-byte SoA chunks, persistent v2 `EntityId`s, **Rank 3** declarative component property reflection (`TypeRegistry` driving Editor Inspector, JSON serialization, MCP `schema.components`, and plugin/host components) & dependency-aware parallel ECS `SystemScheduler` (access-conflict DAG, parallel wave dispatch via `JobSystem`, Graphviz DOT export), canonical pure-CPU `SimulationSession` delivering bit-exact 3-way simulation parity across Standalone `EngineRuntime`, Editor Play mode, and MCP `runtime.step`, **Rank 2** exact fixed-tick budgets & lossless binary `DET2` `.stsave` / `.stsave.json` transactional save restoration (atomic writes, CRC32 validation, `.bak` fallback, rollback on mid-restore faults, including Rank 13 Retarget & Rank 18 `.stvfx` graphs) with 100%-checkpoint deterministic `.streplay` verification across 30/60/120/240 FPS, **Rank 8** multi-hour continuous gameplay soak & streaming-stress harness, and **Rank 19** AI Gameplay Debugger flight recorder (`.sttrace`, `stratum debug-trace --diff --why-failed --export-repro`, MCP `debug.trace_*`, zero-host-path repro bundles).
- **Next-Gen Multi-GPU Vulkan 1.3/1.4 Renderer, Zero-Hitch PSO Prewarm, Upscaling & Multi-Backend RHI (`stratum_render`, `stratum_rhi_core`)**:
  - Dynamic `libvulkan` loader with hardware-validated multi-GPU enumeration & selection (`--gpu`, verified on NVIDIA Blackwell & AMD RADV) plus honest 13-track `HardwareFeatureReport` (`stratum info --backends --json`, MCP `render.capabilities`), cached `RenderGraph` with dead-pass culling & memory aliasing, **Rank 9** zero-hitch async PSO prewarming with persistent `STPC` `VkPipelineCache` & `STSC` v2 content-addressed `ShaderCache` (cold -> warm `0` sync stalls), 4-cascade CSM sun shadows, clustered point/spot/area lights with local shadow atlas, PBR extensions (clearcoat, sheen, subsurface, alpha-mask, sorted alpha-blend), GPU compute particles & **Rank 18** data-driven `.stvfx` multi-stage VFX graphs (3D curl noise, collision/death sub-emitters, ribbons, instanced mesh particles, atomic live hot-reload), CDLOD 4-layer splatmap terrain, and Bridson Poisson-disk wind-animated instanced foliage.
  - **P3 Next-Gen Rendering & Rank 5 Temporal Upscaling**: Geometry-Aware Voxel-Card **Dynamic Diffuse GI (DDGI)** upgraded to **Hardware RT-DDGI**; **Virtualized Geometry** hierarchical cluster DAG with `VK_EXT_mesh_shader` + Hi-Z occlusion culling; **8K Sparse-Page Virtual Texturing** inside a strict `<= 16 MiB` physical tile atlas; **Hardware Ray Tracing** (`VK_KHR_acceleration_structure`, dynamic BLAS refits, Vogel-disk RT soft shadows, `vkCmdTraceRaysKHR` SBT off-screen reflections); **4-Backend Temporal Upscaling** (`NativeTSR+RCAS`, live `libnvidia-ngx.so.1` NVIDIA DLSS probe, AMD FidelityFX FSR 2/3, Intel XeSS, reactive & transparency masks, Halton jitter & mip LOD bias, camera-cut resets, and verified failure-recovery / circuit-breaker fallback telemetry); **XPBD GPU Cloth & Marschner Hair** with skeletal bone pinning & capsule collision; and **Hillaire 2020 Sky-Atmosphere LUTs & Multi-Scattering Volumetric Clouds** with cloud shadows & `.stseq` atmosphere tracks.
  - **Multi-Backend RHI & SSA/CFG Cross-Shader Compiler (`stratum_rhi_core`)**: Clean-room pure-CPU SPIR-V reflector & SSA/CFG body decompiler (`ShaderCrossCompiler` -> `GLSL 460`/`410`, `HLSL SM 6.0`, `MSL 2.3`, `WGSL`; 87/87 unique SPIR-V shaders, 261/261 total `.spv` artifacts passing `spirv-val --target-env vulkan1.3`), live **OpenGL 4.6 Core / EGL 1.5 Surfaceless** backend (dynamic `dlopen`, 0 link-time GL/EGL deps), **CPU Software PBR Rasterizer** (normal/ORM/emissive maps, 4-bone skinning, particles, terrain, SDF UI; works in `cpu-only-release` and WebAssembly), **WebGPU** (WGSL bind-group/pipeline planner, Emscripten/Dawn native path, honest probe & Software fallback), plus OS-guarded **Direct3D 12** & **Apple Metal** backends (`--backend auto|vulkan|opengl|software`).
- **3D Physics, Destruction, Procedural Multi-Biome Worlds, Collaborative Layers, Navigation & AI (`stratum_physics`, `stratum_world`, `stratum_nav`, `stratum_ai`)**: Dynamic SAH BVH, SAT Box-Box & GJK/EPA convex narrowphase, sleeping islands, swept capsule `CharacterController` (stairs, slopes, moving platforms, non-blocking triggers), continuous collision detection (CCD), constraints/joints (`Fixed`, `Distance`, `Hinge`, `BallSocket`, `Slider`), collision layers/masks, **Rank 15 PCG Environment Generation (`.stpcg`)** (`4 × 4 km` multi-biome worlds with hydraulic/thermal erosion, roads, rivers, towns, 19k+ Poisson-disc foliage/props, baked streaming cells), **Rank 17 Voronoi Destruction & Environmental Interaction** (Voronoi fracturing, BFS structural collapse, live NavMesh obstacle breach, pooled physics debris, foliage bending, river/basin water surface ripples + displaced water meshes), **Rank 20 Collaborative World Authoring (`.stlayer`)** (kernel-backed fine-grained cell/entity leases, optimistic CAS, 3-way merge, live `WorldStreamer` layer composition), tiled `NavMesh` + `OffMeshLink` + dynamic carved `NavObstacle` + `CrowdManager` RVO/ORCA avoidance, and `.stbt` Behavior Trees + Sight (LOS raycast) & Hearing `PerceptionSystem`.
- **Advanced Animation, Retargeting, Control Rig, Motion Warping, Audio, UI, Visual Blueprints & Impaired Multiplayer (`stratum_animation`, `stratum_audio`, `stratum_ui`, `stratum_scripting`, `stratum_network`)**: Binary `.glb`/glTF 2.0 skeleton/clip/morph import, `.stanim` Visual Animation Graphs (state machines, 2D blendspaces, masked additive layers, 2-bone & FABRIK IK, root motion, `AnimEvent`s), **Motion Matching** (pose-feature search with AABB pruning), critically-damped spring **Inertialization**, **Procedural Foot Placement / Aim / Hand IK**, **Rank 13 Cross-Skeleton IK Retargeting & 6-Node Control Rig DAG** (FABRIK, 2-bone IK, Look-At, fixed-dt spring secondary physics, floor contact locks, twist distribution), **Rank 14 Motion Warping** (ledge vaults, dynamic melee gap-closers, synced paired finishers, shrine/interaction alignment), GPU compute skinning & morph targets, 48 kHz spatial 3D audio mixer, retained SDF-text `UiContext` (flex layout, nine-slice, controller navigation, unscaled pause tweens), native `.so`/`.stscript` + **`.stbp` Visual Gameplay Blueprints** (typed DAG compiler -> `ScriptVm`, live breakpoints/watch debugger, `[Blueprint]` Editor panel), and **Rank 11 Large-Scale & Impaired Multiplayer Infrastructure** (`stratum server`, `stratum net-test`: 64-client spatial AOI culling, multi-tier interest LODs, spatial shard handoffs with 0 dropped ticks, 100ms RTT lag compensation, matchmaking/sessions, strict per-client kbps budgets, and realistic `lan`/`wifi`/`mobile_4g`/`hostile`/`blackout_3s` UDP impairment & recovery testing).
- **Assets, Incremental Cooking, Blender Round-Trip, Materials v2, Cinematics v2, Streaming, Crash-Resilient Editor & Standalone Deployment (`stratum_assets`, `stratum_scene`, `stratum_editor`)**: `.stmeta` UUIDs (`asset://`), **Rank 10 SHA-256 Asset Dependency Graph & Incremental `AssetCooker`** (BC1/BC3/BC5 compression, deterministic 100% warm cache hits), `AssetResidencyManager` CPU/GPU LRU streaming budgets with deferred eviction, **Lossless Editor–Blender GLB 2.0 Round-Trip** (`stratum export` / `stratum import --preserve-overrides --diff-json`, Blender bridge v2.0), **Rank 1** OS-kernel `flock`/`LockFileEx` `SceneFileLock` with explicit preconditions (`MustBeAbsent`/`ExpectedRevision`/`ForceReplace`) & 3-way merge, **Rank 12** Editor Crash-Resilient WAL `RecoveryJournal` (CRC32-framed edit WAL, periodic atomic autosave, revision-aware 3-way crash recovery), nested/variant `.stprefab`s, **`.stmat` v2 Visual Material Graph** (exposed zero-recompile parameter overrides, GLSL line-to-node debugger, solo-node previews, SPIR-V complexity heatmaps via `stratum material-debug`), **`.stseq` v2 Production Cinematic Sequencer** (Hermite/Bezier curves, Crane/LookAt/CrossBlend rigs, DOF/letterbox/fade/subtitles/material-param/anim-blend/atmosphere tracks, deterministic offline PNG export via `stratum render-sequence`), hardened `.stpartition` asynchronous `WorldStreamer` with corrupt-cell recovery & live `.stlayer` composition (`stratum soak --streaming-stress`), relocatable `cmake --install` SDK with CMake staging helpers + `stratum build --deploy --target all` + 4-stage `stratum deploy verify --relocate`, and native Vulkan+SDL3 `EditorApp` (`stratum editor`) with reflection-driven Inspector, Undo/Redo, multi-select, isolated Play/Stop, `[Blueprint]`, `[Material]`, `[Shader Debug]`, `[Timeline]`, `[Curve Editor]`, `[Frame Debugger]`, `[Memory]`, and 11 `DebugViewMode`s.
- **AI Authoring MCP Server, Automated Quality Gates & Plugin SDK (`stratum_mcp`, `stratum_plugin`, `stratum_cli`)**: Stdio JSON-RPC 2.0 MCP server (`stratum mcp`, **43 built-in structured tools** covering scene CAS/merge/rollback, Blender GLB export/reimport diff, incremental dependency cook, runtime play/step/inspect/assert, render capture, 13-track capabilities & dual-GPU `render.validate_hardware`, physics debug, CPU/GPU frame capture, hardware-budgeted `profiler.capture` & memory snapshots, Blueprint inspect/edit/compile, Material inspect/debug, Cinematic Sequence inspect/edit, PCG environment generation, Voronoi destruction & env interaction, `.stvfx` inspect/edit/hot-reload, AI gameplay debug-trace diff/why-failed/repro export, collaborative world layers/leases/merge, Editor WAL crash recovery, reflection `schema.components`, residency `asset.query`, `diagnostic.snapshot`, and verified `project.package` + dynamic plugin tools), unified `stratum` CLI (works in both GPU and pure-CPU builds) with 22 checked-in PNG visual regression goldens (21 `640x360` manifest baselines across Software 6/6, OpenGL 6/6, Vulkan 9/9 + 1 `320x240` `rank4_render_crate` unit golden via `stratum visual-test --sync-validation`), `validate-render`, `bench --check-budget`, `soak --streaming-stress`, `net-test`, `frame-capture`, `material-debug`, `render-sequence`, `pcg-generate`, `debug-trace`, `collab`, `export`, `crash-dump`, `deploy verify`, `server`, and `info --backends`, and a versioned C11/C++23 `Stratum::PluginAPI` ABI (`STRATUM_PLUGIN_API_VERSION = 1`) with copy-to-temp hot-reload, declarative property reflection, scheduled systems, and 8 extension points. See [`docs/PLUGIN_SDK.md`](docs/PLUGIN_SDK.md).

---

## Same-Host Head-to-Head vs. Base Unreal Engine 5.9 (Measured)

Stratum figures below are fresh 300-frame Release measurements (`1280x720` Vulkan, 60 warmup + 300 timed frames) on **AMD Ryzen 7 9800X3D + NVIDIA RTX PRO 4500 Blackwell (`0x10DE:0x2C31`)**, compared strictly against same-host measurements of base **Unreal Engine `5.9.0-preview-2`** (`/home/brandon/UE5.9-src`, `UnrealEditor -game -vulkan -RenderOffScreen`, warm shader cache, recorded `2026-12-27` / commit `01c7157` on the identical workstation; Lumen/VSM/TSR disabled on baseline scenes for fair PBR parity). Predefined synthetic reference thresholds are strictly separated in `predefined_target_budget` and never mixed with measured UE 5.9 ratios. Full methodology & caveats in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Workload (`1280x720` Vulkan) | Stratum Avg (FPS) | UE 5.9 Avg (FPS) | Measured Speedup | Stratum RSS | UE 5.9 RSS | Stratum Driver VRAM | UE 5.9 VRAM (`nvidia-smi`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`empty`** (Matched Baseline PBR) | **0.052 ms** (`19,180`) | 0.870 ms (`1,149`) | **16.69x** | **283.2 MB** | 3,319.3 MB | **56.1 MiB** | 678.0 MiB |
| **`empty`** (UE 5.9 Default Lumen+VSM+TSR) | **0.052 ms** (`19,180`) | 1.206 ms (`829`) | **23.13x** | **283.2 MB** | 3,532.4 MB | **56.1 MiB** | 1,278.3 MiB |
| **`dense`** (`10,081` Individual Components) | **0.410 ms** (`2,439`) | 13.497 ms (`74`) | **32.92x** | **295.8 MB** | 3,608.5 MB | **56.1 MiB** | 750.0 MiB |
| **`dense`** (UE 5.9 Best-Case Batched ISM) | **0.410 ms** (`2,439`) | 1.273 ms (`786`) | **3.10x** | **295.8 MB** | 3,312.8 MB | **56.1 MiB** | 742.0 MiB |
| **`physics`** (`2,048` Chaos Bodies, 60 Hz) | **2.950 ms** (`339`) | 9.333 ms (`107`) | **3.16x** | **300.9 MB** | 3,460.5 MB | **56.1 MiB** | 742.7 MiB |
| **`nextgen`** (Full Stack + Lumen/VSM/TSR) | **0.428 ms** (`2,335`) | 1.701 ms (`588`) | **3.97x** | **296.2 MB** | 3,387.7 MB | **167.1 MiB** | 1,273.0 MiB |

### Hardware-Specific Performance Regression Budgets (`stratum_bench --check-budget`, Dual-GPU)

Enforced via `./build/benchmarks/stratum_bench --scene all --frames 300 --gpu <0|1> --check-budget --budget-dir benchmarks/budgets` (or `stratum bench --check-budget`), automatically matching hardware-specific profiles in `benchmarks/budgets/` (`nvidia_rtx_pro_4500_blackwell.json`, `amd_radv_raphael_mendocino.json`, `generic_gpu.json`, `software_cpu.json`) on P50/P95/P99 frame time, CPU/GPU time, peak RAM, peak VRAM, draw calls, and `live_bytes == 0`. A run with fewer than 30 measured frames always fails ([what a PASS requires](docs/BENCHMARKS.md#what-a-budget-pass-requires)). Current result: **48/48 checks PASS on both GPUs, `CLEAN (0 live bytes)`**:

| GPU / Profile | Scene | Avg Frame | P50 / P95 / P99 | FPS | CPU / GPU | Peak RSS | Tracked VRAM (Driver) | Budget Limit (Avg / P95) | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **GPU0** NVIDIA RTX PRO 4500 Blackwell (`0x10DE:0x2C31`) | **`empty`** | **0.052 ms** | 0.051 / 0.058 / 0.158 ms | **19,180.0** | 0.052 / 0.042 ms | 283.2 MB | 36.1 MB (56.1 MB) | <= 0.35 / 0.65 ms | **PASS** |
| **GPU0** NVIDIA RTX PRO 4500 Blackwell (`0x10DE:0x2C31`) | **`dense`** | **0.410 ms** | 0.405 / 0.435 / 0.494 ms | **2,439.0** | 0.410 / 0.260 ms | 295.8 MB | 40.1 MB (56.1 MB) | <= 0.75 / 0.95 ms | **PASS** |
| **GPU0** NVIDIA RTX PRO 4500 Blackwell (`0x10DE:0x2C31`) | **`physics`** | **2.950 ms** | 2.892 / 3.971 / 4.118 ms | **339.0** | 2.950 / 0.137 ms | 300.9 MB | 36.9 MB (56.1 MB) | <= 4.50 / 6.50 ms | **PASS** |
| **GPU0** NVIDIA RTX PRO 4500 Blackwell (`0x10DE:0x2C31`) | **`nextgen`** | **0.428 ms** | 0.411 / 0.531 / 0.625 ms | **2,335.2** | 0.428 / 0.405 ms | 305.8 MB | 129.6 MB (167.1 MB) | <= 1.50 / 3.50 ms | **PASS** |
| **GPU1** AMD RADV RAPHAEL_MENDOCINO (`0x1002:0x13C0`) | **`empty`** | **0.935 ms** | 0.934 / 0.973 / 1.001 ms | **1,069.6** | 0.935 / 0.931 ms | 112.1 MB | 36.5 MB (40.7 MB) | <= 2.00 / 2.50 ms | **PASS** |
| **GPU1** AMD RADV RAPHAEL_MENDOCINO (`0x1002:0x13C0`) | **`dense`** | **5.683 ms** | 5.686 / 5.767 / 5.855 ms | **175.9** | 5.683 / 5.680 ms | 119.0 MB | 40.5 MB (40.7 MB) | <= 8.50 / 10.00 ms | **PASS** |
| **GPU1** AMD RADV RAPHAEL_MENDOCINO (`0x1002:0x13C0`) | **`physics`** | **3.015 ms** | 2.869 / 4.026 / 4.237 ms | **331.7** | 3.014 / 2.587 ms | 121.2 MB | 37.3 MB (40.7 MB) | <= 5.50 / 7.50 ms | **PASS** |
| **GPU1** AMD RADV RAPHAEL_MENDOCINO (`0x1002:0x13C0`) | **`nextgen`** | **12.474 ms** | 12.468 / 12.558 / 12.761 ms | **80.2** | 12.474 / 12.457 ms | 121.5 MB | 130.7 MB (152.2 MB) | <= 16.67 / 19.00 ms | **PASS** |

### Flagship 4×4 km Open-World Action RPG Vertical Slice (`samples/aether_frontiers/`, Measured)

Built **100% externally** against a relocated installed Stratum CMake SDK (`find_package(Stratum CONFIG REQUIRED)`, zero source-tree references), **Aether Frontiers: Shattered Horizons** chains all 20 roadmap ranks in a single playable `4 × 4 km` (`4000 m`) 5-biome open-world vertical slice (`AlpinePeak`, `TemperateForest`, `RiverValley`, `AridMesa`, `CoastalWetland`, hydraulic/thermal erosion, roads + river, `19,322` Poisson-disc props/foliage, `16` streaming cells, `2` collaborative `.stlayer` layers, `2` towns *Riverwatch* & *MesaOutpost*, `64` active AI/NPC/enemy characters, Cross-Skeleton IK Retargeting + 6-node Control Rig, 4/4 Motion Warps, Voronoi barricade breach + BFS collapse + NavMesh breach + water ripples/foliage bends, 5-stage `.stvfx` VFX + ribbon trail, DDGI, Sky-Atmosphere, Volumetric Clouds, NativeTSR `1716×966 -> 2560×1440`, Rank 10 SHA-256 incremental cook, and Rank 11 64-client MP scale check):

| Relocated-SDK Run (`aether_frontiers`) | Resolution / Mode | Measured Result | Memory / VRAM / Stability | VVL / SyncVal / Leaks |
|---|---|---|---|---|
| **GPU0 Blackwell — 1440p Release (Cold / Warm)** | `2560 × 1440` Vulkan | **4.906 ms (`203.8 FPS`)** cold / **4.912 ms (`203.6 FPS`)** warm (`P50 4.41 ms`, `P95 7.56 ms`, `GPU 3.89 ms`) | `424.7 MiB` VRAM, **10/10 budget checks PASS** (`<= 8.33 ms`), `pipeline_cache_warm=true`, `0` stalls | `0 / 0`, `live_bytes=0` |
| **GPU0 Blackwell — 1440p + Khronos VVL 1.4.350 & SyncVal** | `2560 × 1440` Vulkan | **5.418 ms (`184.6 FPS`)**, `GPU 3.897 ms`, **10/10 budget checks PASS**, `save=true` | `424.7 MiB` VRAM, `0` sync stalls | **`0` VVL / `0` SyncVal**, `live_bytes=0` |
| **GPU1 AMD RADV — Khronos VVL 1.4.350 & SyncVal** | `1280 × 720` Vulkan | **27.694 ms (`36.1 FPS`)**, `victory=true` | `211.8 MiB` VRAM, `0` sync stalls | **`0` VVL / `0` SyncVal**, `live_bytes=0` |
| **Accelerated 10-Min Vertical Slice (`36,000` ticks)** | `1280 × 720` GPU0 Vulkan (`18.6 s` wall) | `victory=true`, `360` LWC rebases (`204,634 m`), `120+40` fractured+collapsed, `408,910` VFX spawned | `tracked_drift +0.005 MiB`, `vram_drift 0.000 MiB` (`203.6 MiB`), `p99_ratio 1.15x` | **`0 / 0`**, `live_bytes=0` |
| **Accelerated 4.0-Hour Stability Soak (`864,000` ticks)** | `1280 × 720` GPU0 Vulkan (`389.8 s` wall) | `victory=true`, `61,422` ECS entities recycled, `0` physics wraps | **`rss_drift +1.13 MiB`**, **`tracked_drift 0.000 MiB`**, **`vram_drift 0.000 MiB`** (`203.55 MiB`, 15 slabs), **`p99_ratio 0.97x`** | **`0 / 0`**, `live_bytes=0` |
| **Cross-FPS Determinism & Odd-Tick Parity** | `30 / 60 / 120 FPS` + `179 @ 30 FPS` | Exact `300` ticks (`0x33b3de904d2e3ea4` bit-identical across 30/60/120 FPS, GCC/Clang, & Vulkan/Software) & exact `179` ticks | DET2 save/reload (`--verify-save-reload`) bit-exact incl. Retarget + `.stvfx` | `0 / 0`, `live_bytes=0` |

> **Note on the `0 SyncVal` results above:** they were recorded with the validation layer's default settings, which do not check shader reads and writes. The engine now turns that check on (`syncval_shader_accesses_heuristic`), which exposed missing barriers that have since been fixed.

---

## Quick Start

### Build & Run Tests

```bash
git clone https://github.com/bwiemz/Stratum.git
cd Stratum

# Configure & build (Release, warnings-as-errors)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATUM_WERROR=ON
cmake --build build -j4

# Run full automated CTest suite (106 GPU suites / 80 CPU-only suites, incl. Aether Frontiers 4x4km flagship, Aether Citadel, Solaris Vanguard, SDK relocation, deploy verification & all-20-rank E2E)
ctest --test-dir build --output-on-failure -j1 --timeout 240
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
cmake --build build-aether -j4

# Package a self-contained cross-platform standalone deployment bundle (SHA-256/FNV-1a64 checksums, shaders, plugins, runtime binary, run.sh/run.bat/run.command)
./build/src/cli/stratum build samples/aether_citadel/scenes/level1_courtyard.stscene \
  --out dist/aether_citadel --deploy --target all

# Verify bundle integrity, launchers, ELF/PE dynamic deps, plugin ABI, and relocated headless smoke launch from an isolated temp directory
./build/src/cli/stratum deploy verify dist/aether_citadel --target all --relocate --smoke-frames 20 --backend vulkan --json
./build/src/cli/stratum deploy verify dist/aether_citadel --target all --relocate --smoke-frames 20 --backend software --json
```

### Build & Play All Three Standalone Games (`samples/aether_frontiers/`, `samples/aether_citadel/`, & `samples/solaris_vanguard/`)

- **`samples/aether_frontiers/` ("Aether Frontiers: Shattered Horizons" — Flagship 4×4 km Vertical Slice)**: Playable with keyboard and mouse or a gamepad (third-person movement, melee combat with parry and dodge, objectives, checkpoints, save and load), with a scripted showcase run for automated checks. Strictly external pure-SDK 4×4 km 5-biome open-world action RPG vertical slice built solely against an installed/relocated Stratum SDK (`find_package(Stratum CONFIG REQUIRED)` linking `Stratum::Engine`, `Stratum::PluginAPI`, & `Stratum::cli`), chaining all 20 roadmap ranks (`19,322` PCG props, 2 towns, 64 active AI/NPCs, collaborative `.stlayer` streaming, LWC floating-origin rebasing, Cross-Skeleton IK Retargeting + 6-node Control Rig, 4/4 Motion Warps, Voronoi barricade breach + NavMesh update + water ripples, 5-stage `.stvfx` VFX, 1440p `>200 FPS` Blackwell rendering, SHA-256 incremental cook, AI gameplay debugger `.sttrace`, and 4.0-hour `864,000`-tick stability soak).
- **`samples/aether_citadel/` ("Aether Citadel: Relic Run — P3 Edition")**: Standalone 3D action-adventure game built via `find_package(Stratum CONFIG REQUIRED)` (linking `Stratum::Engine` + external `aether_game_plugin` linking only `Stratum::PluginAPI`), exercising full P3 rendering, Motion Matching + Inertializer + Foot/Aim/Hand IK, `.stbp` Blueprints, `.stseq` v2 cinematics, hostile multiplayer, temporal upscaling, save/reload, and pause menus.
- **`samples/solaris_vanguard/` ("Solaris Vanguard: Orbital Bastion")**: Strictly external pure-SDK sci-fi arena wave-defense game built solely against an installed/relocated Stratum SDK (`find_package(Stratum CONFIG REQUIRED)` consuming `Stratum::Engine`, `Stratum::PluginAPI`, `Stratum::cli`, and SDK CMake helpers `stratum_stage_plugin` / `stratum_stage_runtime_shaders` / `stratum_generate_launchers`), featuring grapple-hook physics, custom reflected host/plugin ECS components, P3 rendering, and hostile multiplayer with zero source-tree references.

```bash
# Install relocatable SDK & build Aether Frontiers (4x4 km Flagship Vertical Slice)
cmake --install build --prefix /opt/stratum-sdk
cmake -S samples/aether_frontiers -B build-frontiers -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/opt/stratum-sdk"
cmake --build build-frontiers -j4

# Play Aether Frontiers (opens a window; see the controls below)
./build-frontiers/run.sh
# Let a test player win the whole game through the same controls, with or without a window
./build-frontiers/run.sh --player-bot
./build-frontiers/run.sh --player-bot --headless --render-interval 30
# Watch the scripted showcase run in a window
./build-frontiers/run.sh --autopilot

# Run Aether Frontiers 1440p Vulkan flagship completion + hardware budget + DET2 save/reload + cook + MP scale gate
./build-frontiers/run.sh --headless --width 2560 --height 1440 --gpu 0 --sim-ticks 300 --verify-completion --verify-save-reload --check-budget --cook-verify --mp-scale-check
# Add --verify-upscaler-hardware to test DLSS, FSR and XeSS, as far as they are installed, and the fallback picture on the selected GPU ("upscaler.evidence" in --json-report)
# The multiplayer load report ("mp_scale" in --json-report) is complete for failed runs too. Its "outcome" is passed, too_slow,
# failed or harness_error. --mp-max-tick-p99-ms <ms> sets the server tick limit for slower machines.
# Run accelerated 10-minute vertical slice (36,000 ticks) or 4.0-hour continuous stability soak (864,000 ticks)
./build-frontiers/run.sh --headless --vertical-slice-10min
./build-frontiers/run.sh --headless --soak-hours 4.0

# Build Aether Citadel & Solaris Vanguard out-of-tree against your Stratum build or installed SDK
cmake -S samples/aether_citadel -B build-aether -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/opt/stratum-sdk"
cmake --build build-aether -j4
cmake -S samples/solaris_vanguard -B build-solaris -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/opt/stratum-sdk"
cmake --build build-solaris -j4

# Play interactively (windowed Vulkan + SDL3, full P3 stack)
./build-aether/run.sh --p3-all
./build-solaris/run.sh --p3-all

# Run deterministic headless full P3 completion gate (incl. Motion Matching/IK, Upscaler, Hostile Multiplayer, Save/Reload, Pause -> Victory)
./build-aether/run.sh --headless --p3-all --upscaler auto --upscaler-quality quality --verify-completion --multiplayer-test --net-profile hostile --sim-ticks 180 --verify-save-reload --verify-pause-menu --dump-ppm build-aether/victory_p3.ppm
./build-solaris/run.sh --headless --p3-all --multiplayer-test --net-profile hostile --verify-completion --verify-save-reload --verify-pause-menu

# Run across multiple RHI backends (Vulkan 1.3/1.4, OpenGL 4.6 EGL, or pure-CPU Software rasterizer)
./build-aether/run.sh --headless --frames 15 --backend opengl
./build-aether/run.sh --headless --frames 15 --backend software
```

#### Playing Aether Frontiers

Follow the valley from Riverwatch to the river crossing (a checkpoint), smash the raiders' barricade at MesaOutpost with a heavy attack, defeat the raider captain and activate the shrine. An enemy glows before it strikes: parry just before the hit and strike back for extra damage, or dodge. The mouse is captured while playing and released in the menu.

| Action | Keyboard and mouse | Gamepad |
|---|---|---|
| Move / sprint | `W` `A` `S` `D` / `Shift` | Left stick / press it |
| Look | Mouse | Right stick |
| Light / heavy attack | Left / right click | X / right shoulder |
| Parry / dodge | `Q` / `Left Ctrl` | Left shoulder / B |
| Jump / activate | `Space` / `E` | A / Y |
| Menu (resume, save, load, quit) | `Esc` | Start |

Games are saved in the user's data folder, or in the file given with `--save-slot <path>`. `--replay-out <file>` records the input of a game, and `--player --headless --replay-in <file>` plays it back bit for bit, also at another `--fps`. While recording or playing back, the menu does not load saved games, because a replay is one unbroken game.

### Run Samples, Quality Gates, Debuggers, Dedicated Server, Editor, MCP Server & Benchmarks

```bash
# Built-in Citadel feature demo (`stratum_demo` with --p3-all or individual flags) & `orbital_foundry`
./build/samples/stratum_demo/stratum_demo --headless --p3-all --frames 60 --verify-save-reload
./build/samples/orbital_foundry/orbital_foundry --headless --frames 120 --nextgen --dump-ppm build/orbital_foundry.ppm

# Inspect host platform, RHI backends (`vulkan`, `opengl`, `d3d12`, `metal`, `webgpu`, `software`), multi-GPU devices, 13 feature tracks & 4 upscalers
./build/src/cli/stratum info --backends --json

# Golden visual regression + Vulkan synchronization validation gate (22 checked-in PNGs: 21 640x360 manifest baselines — Software 6/6, OpenGL 6/6, Vulkan 9/9 — + 1 320x240 unit golden)
./build/src/cli/stratum visual-test --manifest tests/golden/manifest.json --backend vulkan --sync-validation --json -
./build/src/cli/stratum visual-test --manifest tests/golden/manifest.json --backend opengl --json -
./build/src/cli/stratum visual-test --manifest tests/golden/manifest.json --backend software --json -

# Long-duration stability soak & large-world async streaming stress harness
./build/src/cli/stratum soak --scene samples/aether_citadel/scenes/level1_courtyard.stscene --frames 600 --backend vulkan --json -
./build/src/cli/stratum soak --streaming-stress --grid 4 --frames 48 --teleports 4 --budget-mb 10 --backend software --json -

# Lossless GLB 2.0 round-trip export & 3-way override-preserving reimport diff
./build/src/cli/stratum export samples/aether_citadel/scenes/level1_courtyard.stscene --out build/courtyard.glb --json
./build/src/cli/stratum import build/courtyard.glb --out build/reimp --as scene --preserve-overrides --diff-json --json

# Single-frame CPU/GPU RenderGraph & memory frame debugger + Chrome Trace export
./build/src/cli/stratum frame-capture samples/aether_citadel/scenes/level1_courtyard.stscene --out build/frame_capture.json --trace build/frame_trace.json

# .stmat v2 visual material compiler, SPIR-V complexity heatmap & solo-node debugger
./build/src/cli/stratum material-debug tests/golden/materials/golden_crystal.stmat --complexity --json
./build/src/cli/stratum material-debug tests/golden/materials/golden_crystal.stmat --solo-node RimFresnel --false-color --json

# Deterministic offline .stseq v2 cinematic PNG export with per-frame hash manifest
./build/src/cli/stratum render-sequence samples/aether_citadel/scenes/level1_courtyard.stscene --sequence samples/aether_citadel/sequences/citadel_cinematic_v2.stseq --out-dir build/seq_out --fps 24 --start 0 --end 0.25 --manifest --json

# Live UDP impaired multiplayer verification & multi-shard dedicated server loopback
./build/src/cli/stratum net-test --profile hostile --json
./build/src/cli/stratum server --loopback-bots 16 --shards 4 --ticks 60 --net-profile hostile --json

# Atomic .stcrash.json diagnostic snapshot capture (or controlled fatal signal handler test)
./build/src/cli/stratum crash-dump --out build/diagnostic_snapshot.stcrash.json --reason health_check --json

# Visual Scene, Blueprint, Material, Timeline & Frame Debugger Editor (windowed or --headless; 11 debug views)
./build/src/cli/stratum editor samples/aether_citadel/scenes/level1_courtyard.stscene --plugin build-aether/plugins/libaether_game_plugin.so

# Stdio JSON-RPC 2.0 MCP Server (43 built-in tools across scene, assets/GLB/cook, runtime, render, physics, frame-capture/memory, blueprints, materials, cinematics, PCG, destruction, VFX, debug-trace, collab world, recovery, reflection & diagnostics)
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
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Reproducible benchmark methodology, measured same-host head-to-head vs. base Unreal Engine 5.9, hardware-specific regression budgets, and predefined synthetic target budgets.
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
│   ├── aether_frontiers/        # Flagship pure-SDK 4x4 km open-world action RPG vertical slice (all 20 ranks) + external plugin
│   ├── aether_citadel/          # Standalone external game ("Aether Citadel: Relic Run") + external plugin
│   ├── solaris_vanguard/        # Pure external-SDK game ("Solaris Vanguard: Orbital Bastion") + external plugin
│   ├── stratum_demo/            # Built-in Citadel feature integration showcase
│   ├── orbital_foundry/         # Physics + PBR + input sample
│   └── sample_plugin/           # Reference plugin & ABI negative-test plugins
├── benchmarks/                  # Reproducible benchmark suite (stratum_bench) + hardware budgets & regression baselines
├── tests/                       # 106 CTest suites (80 CPU-only) + 22 checked-in PNG goldens (21 640x360 manifest + 1 320x240 unit) + all-20-rank flagship E2E
└── docs/                        # Guides, SDK docs, schema reference, architecture, benchmarks
```

---

## License

Stratum is licensed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.
