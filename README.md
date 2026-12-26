# Stratum

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: C++23](https://img.shields.io/badge/C%2B%2B-23-00599C.svg)](CMakeLists.txt)
[![Graphics: Vulkan 1.3/1.4](https://img.shields.io/badge/Vulkan-1.3%2F1.4-AC162C.svg)](include/stratum/rhi/vk_abi.hpp)

**Stratum** is an open-source, MIT-licensed 3D game engine written from scratch in modern **C++23** and **Vulkan 1.3/1.4** (`GLSL 460` -> `SPIR-V`), engineered for production 3D game development with minimal runtime overhead and first-class ergonomics for both **human developers** and **AI coding agents**.

---

## Key Highlights

- **Zero-Bloat Modern C++23 Core (`stratum_core`)**: Explicit `ArenaAllocator`, `LinearFrameAllocator`, and `FixedPoolAllocator` backed by atomic per-tag `MemoryTracker` accounting (`0` live bytes verified at teardown), AVX2/FMA SIMD math (`Vec3`, `Vec4`, `Quat`, `Mat4`, `AABB`, `Frustum`), and a lock-free Chase-Lev work-stealing `JobSystem`.
- **16 KiB SoA Archetype ECS (`stratum_ecs`)**: Cache-resident `16,384`-byte structure-of-arrays chunks, generational `Entity` handles, direct `World::each_chunk` span iteration, and cycle-safe transform hierarchy propagation.
- **GPU-Driven Vulkan 1.3/1.4 Renderer (`stratum_render`)**: Self-contained Vulkan ABI and dynamic `libvulkan.so.1` loader, cached `RenderGraph` with dead-pass culling + transient memory aliasing + `synchronization2` barrier batching, separate main-camera & directional-light compute frustum culling (`cull.comp` / `meshlet_cull.comp`), `vkCmdDrawIndexedIndirectCount` depth-only shadow pass (`2048x2048` `D32_SFLOAT`), Cook-Torrance GGX PBR HDR pass, plus optional Next-Gen stack (`VK_EXT_descriptor_indexing` bindless PBR textures, 3-level meshlet LODs, `32x8x32` GI probes + hazard-free SSR, half-res SSAO, 5-mip Karis bloom, and Halton-jittered TAA).
- **3D Physics & Sleeping Islands (`stratum_physics`)**: Dynamic SAH BVH broadphase with static plane separation, analytic fast paths + SAT Box-Box 4-point manifold clipping + general GJK/EPA convex narrowphase, warm-started Sequential Impulse solver, connected-component sleeping islands, and raycasting.
- **Skeletal Animation, Spatial Audio, Scripting, Networking & Visual Editor (`stratum_animation`, `stratum_audio`, `stratum_scripting`, `stratum_network`, `stratum_editor`)**: glTF 2.0 skeleton/clip loading + SLERP state-machine blending + compute `skinning.comp` directly into `Renderer::vertex_buf_`; lock-free `48 kHz` `256`-frame spatial 3D audio mixer with Woodworth HRTF ITD/ILD, Doppler, and `16 KiB` streaming; hot-reloadable native C++23 `.so` modules + `.stscript` register bytecode VM; non-blocking UDP/Loopback replication with spatial interest culling and client prediction/reconciliation; and a native Vulkan+SDL3 visual scene editor (`stratum editor`) with live `.stscene` disk sync and full headless parity.
- **Compact Binary Assets (`stratum_assets`)**: `24`-byte `PackedVertex` (octahedral snorm16x2 normals/tangents + `f16` UVs), `64`-byte `StMeshHeader` `.stmesh` binary format, procedural mesh URIs (`proc://cube`, `proc://sphere`, `proc://plane`, `proc://capsule`, `proc://cylinder`, `proc://torus`), and original `.obj` and `.gltf` 2.0 loaders.
- **Human & AI Authoring Workflows (`stratum_scene`, `stratum` CLI)**: Text-first `.stscene` DSL, lossless JSON roundtrip (`scene_to_json` / `scene_from_json`), fluent C++23 `SceneBuilder`, deterministic `InputSystem::inject_action` / `inject_axis`, and headless offscreen rendering (`--headless --frames N --dump-ppm`).

---

## Quick Start

### Build & Run Tests

```bash
git clone https://github.com/bwiemz/Stratum.git
cd Stratum

# Configure & build (Release)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run full automated unit & integration test suite
ctest --test-dir build --output-on-failure
```

### Run the 3D Sample Project (`orbital_foundry`) & Visual Editor

```bash
# Headless deterministic verification (120 frames + PPM framebuffer output)
./build/samples/orbital_foundry/orbital_foundry --headless --frames 120 --dump-ppm build/orbital_foundry.ppm

# Next-Gen rendering + spatial 3D audio mode
./build/samples/orbital_foundry/orbital_foundry --headless --frames 120 --nextgen --dump-ppm build/orbital_foundry_nextgen.ppm

# Interactive windowed SDL3 + Vulkan mode
./build/samples/orbital_foundry/orbital_foundry

# Launch the native Vulkan+SDL3 visual scene editor (or pass --headless --frames 10)
./build/src/cli/stratum editor samples/orbital_foundry/scenes/foundry.stscene
```

### Run the Benchmark Suite

```bash
# Via standalone benchmark runner (all 4 standardized scenes, 60 warmup + 300 timed frames)
./build/benchmarks/stratum_bench --frames 300 --json build/bench_results.json

# Or via unified stratum CLI
./build/src/cli/stratum bench --scene all --frames 300 --json build/bench_results.json
```

---

## Human vs. AI Authoring Overview

Unlike editor-locked engines that scatter scene state across opaque binary `.uasset` / `.umap` files, Stratum stores scenes as clean, version-controllable `.stscene` text files and exposes a single unified CLI (`stratum`) plus C++23 `SceneBuilder`:

| Workflow Need | Human Developer Workflow | AI Agent Workflow |
|---|---|---|
| **Project bootstrap** | `stratum init my_game` creates `CMakeLists.txt`, `src/main.cpp`, and `scenes/main.stscene` in 1 command | Same single-command bootstrap; zero GUI wizard required |
| **Scene inspection** | `stratum inspect scenes/main.stscene` prints human-readable hierarchy, bounds, and validation | `stratum inspect scenes/main.stscene --json` emits structured JSON + `summary` validation object |
| **Scene editing** | Edit `.stscene` directly in any text editor or use `stratum add` / `set` / `remove` | Deterministic CLI mutations (`stratum add/set/remove`) or JSON roundtrip (`scene_from_json`) |
| **Validation & packing** | `stratum validate` + `stratum build` checks cycles/URIs and packs `.stmesh` assets | Pre-flight static validation catches missing parents, cycles, and bad physics params before launch |
| **Gameplay & verification** | C++23 `SceneBuilder` + `InputSystem` + `PhysicsWorld`, run windowed or `--headless` | `--headless --frames N --dump-ppm` + `InputSystem::inject_action`/`inject_axis` for zero-GUI deterministic verification |

---

## Performance & Memory Snapshot (1280x720, Vulkan 1.4, RTX PRO 4500 Blackwell + Ryzen 7 9800X3D)

| Scene | Stratum Avg Frame | Stratum FPS | Stratum RSS | Stratum VRAM (Tracked / Driver) | Speedup vs UE 5.9 / Proj. UE6 | RAM Ratio vs UE 5.9 / Proj. UE6 |
|---|---|---|---|---|---|---|
| **empty** (1 plane, sun, camera) | `0.038 ms` | `26,612.8` | `228.69 MB` | `31.04 MB` / `36.38 MB` | `111.77x` / `79.84x` | `0.139x` / `0.169x` |
| **dense** (10,081 PBR instances) | `0.587 ms` | `1,703.8` | `166.68 MB` | `35.35 MB` / `36.38 MB` | `31.52x` / `20.45x` | `0.058x` / `0.076x` |
| **physics** (2,048 dynamic rigid bodies + PBR) | `2.601 ms` | `384.4` | `168.27 MB` | `31.93 MB` / `36.38 MB` | `9.23x` / `6.15x` | `0.066x` / `0.084x` |
| **nextgen** (1,201 meshlet/textured/skinned + GI/SSR/SSAO/Bloom/TAA + 3D audio + scripts) | `0.208 ms` | `4,800.9` | `224.60 MB` | `52.63 MB` / `83.38 MB` | `134.43x` / `86.42x` | `0.066x` / `0.086x` |

Full methodology, cited Unreal Engine 5.9 baselines, and projected Unreal Engine 6 targets are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Documentation Index

- [`docs/QUICKSTART.md`](docs/QUICKSTART.md) — Step-by-step human guide to creating, inspecting, modifying, building, and running a 3D scene + C++ gameplay project (with UE 5.9 comparison).
- [`docs/AI_WORKFLOW.md`](docs/AI_WORKFLOW.md) — AI-agent declarative/programmatic authoring, JSON schema inspection, and headless verification guide.
- [`docs/USABILITY_RUBRIC.md`](docs/USABILITY_RUBRIC.md) — Structured evaluation rubric and hands-on checklist comparing Stratum vs. Unreal Engine 5.9.
- [`docs/SCENE_SCHEMA.md`](docs/SCENE_SCHEMA.md) — Complete reference for `.stscene` syntax, JSON format, `SceneBuilder` C++ API, and `.stmesh` binary layout.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Deep dive into Stratum's C++23 & Vulkan 1.3/1.4 subsystem architecture.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Reproducible benchmark methodology, hardware specs, recorded metrics, and cited UE 5.9 / projected UE6 comparisons.

---

## Repository Layout

```text
Stratum/
├── CMakeLists.txt               # Root C++23 build & StratumConfig export
├── LICENSE                      # MIT License
├── cmake/                       # StratumShaders.cmake (glslc -> SPIR-V header) & StratumConfig.cmake.in
├── include/stratum/             # Public C++23 headers per subsystem
├── src/                         # Subsystem implementations + unified stratum CLI
├── shaders/                     # GLSL 460 compute, vertex, and fragment shaders
├── samples/orbital_foundry/     # Runnable 3D physics + PBR + input sample game
├── benchmarks/                  # Reproducible benchmark suite (stratum_bench)
├── tests/                       # CTest unit & integration test suites
└── docs/                        # Guides, schema reference, architecture, benchmarks
```

---

## License

Stratum is licensed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.
