# Stratum Engine Architecture

Stratum is built from scratch in **C++23** and **GLSL 460 (SPIR-V / Vulkan 1.3–1.4)** with zero copied open-source core code and zero external runtime scripts. Every subsystem sits on a strict acyclic dependency DAG designed for cache locality, deterministic memory accounting, and multi-core / GPU-driven throughput.

---

## 1. Subsystem Dependency DAG

```text
stratum_core
  ├── stratum_ecs            ──> stratum_core
  ├── stratum_platform       ──> stratum_core (private: SDL3::SDL3; PlatformCaps CPU-only safe)
  ├── stratum_assets         ──> stratum_core
  ├── stratum_terrain_core   ──> stratum_core
  ├── stratum_particles_core ──> stratum_core, stratum_ecs
  ├── stratum_rhi_core       ──> stratum_core, stratum_ecs, stratum_assets, stratum_terrain_core (0 GPU/SDL/GL deps!)
  ├── stratum_physics        ──> stratum_core, stratum_ecs, stratum_terrain_core
  ├── stratum_nav            ──> stratum_core, stratum_ecs, stratum_assets, stratum_physics
  ├── stratum_ai             ──> stratum_core, stratum_ecs, stratum_physics, stratum_nav
  ├── stratum_render         ──> stratum_core, stratum_ecs, stratum_assets, stratum_terrain_core, stratum_particles_core, stratum_rhi_core, stratum_platform (private: dl)
  ├── stratum_animation_core ──> stratum_core, stratum_ecs, stratum_assets
  │     └── stratum_animation──> stratum_animation_core, stratum_render
  ├── stratum_audio          ──> stratum_core, stratum_ecs (private: SDL3::SDL3)
  ├── stratum_ui_core        ──> stratum_core, stratum_platform
  │     └── stratum_ui       ──> stratum_ui_core, stratum_render
  ├── stratum_scripting      ──> stratum_core, stratum_ecs, stratum_physics, stratum_platform, stratum_audio (private: dl)
  ├── stratum_network        ──> stratum_core, stratum_ecs, stratum_physics
  ├── stratum_plugin         ──> stratum_core (Stratum::PluginAPI header-only ABI)
  ├── stratum_scene          ──> stratum_core, stratum_ecs, stratum_assets, stratum_terrain_core, stratum_particles_core
  │     └── stratum_scene_cli──> stratum_scene, stratum_plugin
  ├── stratum_runtime        ──> core, ecs, assets, scene, platform, render, physics, nav, ai, animation, audio, ui, scripting, network, plugin
  ├── stratum_editor         ──> stratum_runtime, stratum_scene_cli (incl. [Blueprint] graph editor)
  ├── stratum_mcp_core       ──> stratum_scene_cli, stratum_scripting, stratum_plugin
  │     └── stratum_mcp      ──> stratum_mcp_core, stratum_runtime
  ├── stratum_bench_lib      ──> stratum_runtime
  │     └── stratum_bench
  └── stratum (stratum_cli)  ──> stratum_runtime, stratum_editor, stratum_mcp, stratum_bench_lib
```

- **Decoupled Scene Layer**: `stratum_scene` depends only on POD descriptors in `include/stratum/ecs/components.hpp` (`RigidBodyDescComponent`, `ColliderDescComponent`, `MaterialComponent`, `MeshRendererComponent`, `SkinnedMeshComponent`, `AudioSourceComponent`, `AudioListenerComponent`, `ScriptComponent`, `NetworkIdentityComponent`) and emits `SceneResourceBinding` vectors in `EntityMap`—never linking `stratum_render`, `stratum_physics`, `stratum_animation`, `stratum_audio`, `stratum_scripting`, or `stratum_network`.
- **Zero-GUI Parity**: No engine core, ECS, scene, render, physics, animation, audio, scripting, or network library links `stratum_editor`. Only the `stratum` CLI binary links `stratum_editor` for `stratum editor`.
- **Header Isolation**: Public headers in `include/stratum/platform/` and `include/stratum/audio/` intentionally omit `<SDL3/SDL.h>` and `<SDL3/SDL_vulkan.h>` so `stratum_render`'s self-contained Vulkan ABI header (`include/stratum/rhi/vk_abi.hpp`) never collides with external SDK typedefs.

---

## 2. Core Runtime, Memory, SIMD Math & Job System (`stratum_core`)

### Deterministic Allocators & `MemoryTracker` (`include/stratum/core/memory.hpp`)
- **Zero-Alloc Frame Hot Path**:
  - `LinearFrameAllocator`: triple-buffered monotonic bump scratch allocator (`reset()` at frame start, O(1) bump).
  - `ArenaAllocator`: page-aligned monotonic block arena (`64 KiB` default blocks) with `mark()` / `rewind()`.
  - `FixedPoolAllocator`: O(1) intrusive freelist slab pool for fixed-size objects.
- **Explicit Tag Accounting**: `MemoryTracker` maintains atomic per-tag counters (`Core`, `ECS`, `Render`, `Physics`, `Assets`, `Scene`, `Animation`, `Editor`, `Audio`, `Scripting`, `Network`, `Temp`) without hooking global `operator new`/`delete`. At clean engine teardown, `MemoryTracker::total_live_bytes() == 0` is enforced by tests, samples, and benchmarks.

### AVX2/FMA SIMD Math (`include/stratum/core/math.hpp`)
- `Vec3`, `Vec4`, `Quat`, and column-major `Mat4` are `alignas(16)` and use x86_64 AVX2/SSE/FMA intrinsics (`_mm_fmadd_ps`, `_mm_shuffle_ps`, `_MM_TRANSPOSE4_PS`) with `if consteval` / scalar fallbacks.
- `Mat4::perspective_vk` outputs Vulkan `[0, 1]` Z depth and Y-down NDC (`proj[1][1] *= -1`).
- `Frustum::from_view_proj` implements Gribb-Hartmann plane extraction for `[0, 1]` clip depth.

### Work-Stealing `JobSystem` (`include/stratum/core/job_system.hpp`)
- Lock-free **Chase-Lev** `WorkStealingDeque` (`4096`-slot ring per `std::thread` worker) + inline `48`-byte small-functor optimization in `JobNode` (avoids heap allocations for small lambdas).
- `parallel_for(count, grain, fn)` and `wait(JobHandle)`: calling threads participate in job stealing while waiting, preventing thread-pool starvation deadlocks.

---

## 3. 16 KiB SoA Archetype ECS (`stratum_ecs`)

- **Generational Entities (`include/stratum/ecs/entity.hpp`)**: `Entity { uint32_t index; uint32_t generation; }` prevents stale handle aliasing after destruction and index recycling.
- **16 KiB SoA Chunks (`include/stratum/ecs/archetype.hpp`)**: `kChunkSize = 16384`. Every `Chunk` packs `Entity[]` and aligned SoA component columns into a single `16 KiB` block (`MemoryTag::ECS`), maximizing L1/L2 cache line utilization during linear iteration.
- **Query Modes (`include/stratum/ecs/world.hpp`)**:
  - `World::each<Ts...>(fn)` for ergonomic per-entity callbacks.
  - `World::each_chunk<Ts...>(fn)` for direct `std::span<Entity>, std::span<Ts>...` SoA vectorization.
- **Cycle-Safe Hierarchy**: `attach_child`, `unlink_hierarchy`, and `propagate_transforms` validate `is_alive()` and guard against hierarchy cycles.

---

## 4. Vulkan 1.3/1.4 GPU-Driven Renderer (`stratum_render`)

### Self-Contained Vulkan ABI & `GpuAllocator` (`include/stratum/rhi/`)
- `vk_abi.hpp` defines LP64 Vulkan 1.0–1.4 C ABI structs, bitmasks (`VkFlags64` for `synchronization2`), and `PFN_vk*` types without requiring `/usr/include/vulkan/vulkan.h`.
- `VkDispatchTable` loads `libvulkan.so.1` via `dlopen` and resolves global, instance, and device entry points dynamically.
- `GpuAllocator` sub-allocates from `8 MiB` initial / `32 MiB` device-local and host-visible slabs, tracking `tracked_used_bytes`, `tracked_peak_bytes`, and `VK_EXT_memory_budget` driver usage/budget.

### Render Graph with Transient Memory Aliasing (`include/stratum/render/render_graph.hpp`)
- Virtual `RGImageHandle` / `RGBufferHandle` resources and `add_compute_pass` / `add_graphics_pass` / `add_transfer_pass` builders.
- `RenderGraph::compile()` performs:
  1. **Dead-pass culling** (backwards liveness reachability from marked outputs and side-effect passes).
  2. **Exact lifetime interval computation** `[first_pass, last_pass]`.
  3. **Transient memory aliasing** (packs non-overlapping transient resources at shared heap offsets, measurable via `alias_savings_bytes()`).
  4. **`synchronization2` barrier batching** (`vkCmdPipelineBarrier2`). The graph remembers every stage that has read a resource since its last write, so a later write waits for all of them and each new reader stage waits for that write.
- Passes are wrapped in debug-utils labels, and validation messages end with `[pass: <name>]`.
- Dispatches recorded outside the graph use `rhi::cmd_compute_write_barrier()` (`include/stratum/rhi/vk_barriers.hpp`). `rhi::declare_disjoint_compute_writes()` marks dispatches that write separate ranges of one buffer: the validation layer tracks whole buffers, so without it they are reported as overlapping. It records a barrier only while validation is active.

### Baseline & Next-Gen GPU-Driven PBR Pipelines (`shaders/`)
All GLSL 460 shaders are compiled to SPIR-V at build time by `glslc` via `cmake/StratumShaders.cmake` and embedded directly as `uint32_t` arrays (100% CWD-independent). The `RenderGraph` per-slot graph is cached and compiled only on init, resize, or feature-toggle change:

1. **`cull.comp` / `meshlet_cull.comp`**: Computes world-space bounding spheres from `64`-byte `GpuInstanceData` and performs **two independent frustum culls** in one dispatch (main camera + directional light). When `enable_meshlets` is true, `meshlet_cull.comp` selects `LOD0`/`LOD1`/`LOD2` per instance by projected screen radius and frustum/normal-cone culls `<= 64`-vert / `<= 124`-tri meshlets.
2. **`gi_probe.comp`** *(Next-Gen)*: Updates a `32x8x32` world-space irradiance probe grid (`R16G16B16A16_SFLOAT` 3D image) with temporal hysteresis.
3. **`shadow.vert`**: Depth-only `dynamicRendering` pass (`2048x2048` `D32_SFLOAT`, zero fragment shader) driven by `vkCmdDrawIndexedIndirectCount`.
4. **`pbr.vert` + `pbr.frag` / `pbr_nextgen.vert` + `pbr_nextgen.frag`**: Driven by `vkCmdDrawIndexedIndirectCount` into `R16G16B16A16_SFLOAT` HDR + depth. Next-Gen adds `VK_EXT_descriptor_indexing` bindless PBR textures (`albedo`, tangent-space `normal`, `ORM`, `emissive`), GI probe irradiance, `R16G16_SFLOAT` motion vectors, and `R16G16B16A16_SFLOAT` normal/roughness G-buffer outputs.
5. **`ssao.comp` + `ssao_blur.comp`** *(Next-Gen)*: Half-resolution 16-tap hemisphere SSAO + depth-aware blur into transient aliased `R8_UNORM` targets.
6. **`ssr.comp`** *(Next-Gen)*: Hazard-free post-PBR Screen-Space Reflections reading completed `hdr_img_`, depth, and normal/roughness into transient `hdr_lit_img_`.
7. **`taa.comp`** *(Next-Gen)*: Halton(2,3) projection jitter + velocity reprojection + 3x3 YCoCg variance clamping against a persistent history target.
8. **`bloom_downsample.comp` + `bloom_upsample.comp`** *(Next-Gen)*: 5-mip Karis-weighted bright-pass downsample and tent upsample in transient aliased targets.
9. **`tonemap.comp`**: ACES filmic tonemapping + linear-to-sRGB (compositing optional SSAO + Bloom) into `ldr_img_` (`R8G8B8A8_UNORM`), followed by an optional `OverlayCallback` hook for `stratum_editor`.
- **Non-Stalling GPU Timestamps**: `kMaxFramesInFlight = 2` ring of `VK_QUERY_TYPE_TIMESTAMP` pools reads back frame `N - 2` without `vkQueueWaitIdle` stalls during timed loops.

---

## 5. 3D Rigid-Body Physics (`stratum_physics`)

- **Broadphase (`include/stratum/physics/bvh.hpp`)**: `DynamicBvh` with `0.08 m` fat-AABB margins, surface-area heuristic insertion, and AVL tree rotations for finite colliders (`Sphere`, `Box`, `Capsule`). Infinite `ShapeType::Plane` colliders live in a dedicated static plane list outside the BVH so SAH never sees infinite bounds.
- **Narrowphase (`include/stratum/physics/narrowphase.hpp`)**:
  - Analytic fast paths: `collide_sphere_sphere`, `collide_sphere_box`, `collide_sphere_plane`, `collide_box_plane`, `collide_capsule_plane`.
  - `collide_box_box`: SAT + Sutherland-Hodgman 4-point clipped contact manifolds for stable stacking.
  - `gjk_intersect` + `epa_penetration`: general convex narrowphase fallback using exact `support_world`.
- **Solver & Sleeping Islands (`include/stratum/physics/physics_world.hpp`)**:
  - Fixed `1/60 s` timestep (`kMaxSubsteps = 4`), semi-implicit Euler integration with world-space inertia tensor `R * I_local^-1 * R^T`.
  - Warm-started Sequential Impulse solver (`8` velocity iterations, `3` split-impulse position iterations) with Coulomb friction (`mu = sqrt(mu_a * mu_b)`).
  - Union-Find **sleeping islands**: bodies below `0.05 m/s` linear and `0.05 rad/s` angular velocity for `>= 0.5 s` sleep with zero solver cost and wake immediately upon collision, impulse, or support modification.
  - `sync_from_ecs` / `sync_to_ecs` automatically create/destroy `PhysicsWorld` bodies as ECS entities enter/leave the world and wake overlapping bodies when supports move.

---

## 6. Phase 2 Subsystems (Animation, Editor, Audio, Scripting, Networking)

- **Skeletal Animation, Motion Matching, Inertialization, Procedural IK & GPU Skinning (`stratum_animation`)**:
  - `load_gltf_skinned` decodes glTF 2.0/GLB skeletons (`<= 256` joints), `JOINTS_0`/`WEIGHTS_0`, and `LINEAR`/`STEP`/`CUBICSPLINE` animation clips.
  - `AnimationStateMachine` & `.stanim` Visual Animation Graphs evaluate shortest-arc SLERP pose blending, 2D blendspaces, additive layers, crossfades, root motion, and `AnimEvent`s.
  - **Motion Matching & Inertialization (`motion_matching`, `inertializer`)**: Pose-feature database search with trajectory matching and AABB branch pruning paired with critically-damped spring inertial pose blending for seamless zero-pop transitions.
  - **Procedural IK**: 2-bone analytic IK, multi-joint FABRIK with cone constraints, raycast `FootPlacementIk` (pelvis drop + ankle slope alignment), `AimIk` (multi-bone yaw/pitch tracking), and `HandIk` (world-target grasp reach), all losslessly serialized in `DET2` save snapshots.
  - `GpuSkinningSystem` (`shaders/skinning.comp`) transforms rest `SkinnedVertex` (`48` bytes) directly into per-frame slices of `Renderer::vertex_buf_` via `Renderer::set_skinning_callback`, enabling multi-instance pose independence across both Shadow and PBR passes.
- **Visual Scene, Blueprint, Material, Timeline & Frame Debugger Editor (`stratum_editor`)**:
  - Zero-dependency native Vulkan+SDL3 immediate-mode UI (`UiCanvas` with embedded `8x8` procedural ASCII bitmap font) rendered via `Renderer::set_overlay_callback`, supporting `EditorConfig::headless = true` for deterministic CI verification.
  - `EditorViewport` (orbit/pan/fly + ray-OBB picking), `TransformGizmo` (`Translate`/`Rotate`/`Scale` 3D handles + snapping), Hierarchy & reflection-driven Inspector panels, `[Blueprint]` graph editor, `[Material]` & `[Shader Debug]` panels, `[Timeline]` & `[Curve Editor]` panels, `[Frame Debugger]` & `[Memory]` live visualizer panels, and `LiveSceneSync` (atomic `.stscene` write + FNV-1a self-reload suppression + external hot-reload).
- **Spatial 3D Audio (`stratum_audio`)**:
  - Lock-free `256`-frame quantum mixer (`48 kHz` canonical rate), SPSC command ring, Woodworth spherical-head HRTF ITD/ILD binaural spatialization, inverse-clamped distance attenuation, Doppler pitch shift, RIFF/WAV + `audio://` procedural synth decoding, `16 KiB` SPSC `StreamingAudioSource` prefetching, and headless-safe SDL3 device refcounting.
- **Gameplay Scripting & Hot-Reload (`stratum_scripting`)**:
  - Native C++23 `.so` hot-reload (`ScriptModuleHost` with header-only C ABI `script_abi.hpp` preserving `MemoryTracker` isolation across DSO boundaries and serializing live instance state across reloads).
  - Compact register bytecode VM (`ScriptVm`) compiling readable `.stscript` rules and `.stbp` Blueprint graphs with zero heap allocations during `execute_frame()`.
- **Multiplayer Networking, Large-Scale Infrastructure & Real Impairment Testing (`stratum_network`)**:
  - Non-blocking POSIX UDP (`UdpTransport`), deterministic `LoopbackTransport`, and configurable `ImpairedTransport` (`lan`, `wifi`, `mobile_4g`, `hostile`, `blackout_3s` simulating latency/jitter, Gilbert-Elliott burst loss, reordering, duplication, bandwidth caps, and 3s blackouts) with explicit little-endian wire packing, bounded reliable-ordered resend queue, delta-compressed `ReplicationServer` / `SnapshotInterpolator`, multi-tier interest LODs, spatial shard handoffs (`0` dropped ticks), 100ms RTT lag compensation, matchmaking/session flow, per-client kbps budget enforcement, `stratum server`, and `stratum net-test`.

---

## 7. Phase 3 Advanced Subsystems (Ranks 26–35)

- **Geometry-Aware Dynamic Diffuse GI & Hardware Ray Tracing (`ddgi_renderer`, `ray_tracing_renderer`)**:
  - 64x32x64 6-face surface radiance voxel cache + 64-ray Fibonacci DDA probe tracer (`gi_voxelize.comp`, `gi_trace_probes.comp`, `gi_probe_update.comp`) writing octahedral irradiance & Chebyshev visibility atlases with probe relocation.
  - Hardware `VK_KHR_acceleration_structure` BLAS/TLAS manager with in-place dynamic BLAS refits (`UPDATE_KHR`), `VK_KHR_ray_query` Vogel-disk RT soft shadows & RT-DDGI upgrade (`rt_gi_trace.comp`), and `VK_KHR_ray_tracing_pipeline` SBT off-screen reflections (`rt_reflections.rgen/.rmiss/.rchit`).
- **Virtualized Geometry & 8K Sparse-Page Virtual Texturing (`virtual_geometry_renderer`, `virtual_texture_renderer`)**:
  - Hierarchical cluster DAG (`<= 64` verts / `<= 124` tris per cluster, crack-free screen-error cuts) driven via `VK_EXT_mesh_shader` (`vgeo.task` / `vgeo.mesh`) + Hi-Z occlusion culling with universal indirect fallback.
  - Feedback-driven 8K (`8192x8192`) sparse-page Virtual Texture cache streaming 128x128 tiles with 4px borders into a strict `<= 16 MiB` physical VRAM atlas (`vt_feedback_resolve.comp`).
- **Temporal Upscaling (4-Backend Matrix), GPU Cloth/Hair & Physical Sky/Clouds (`upscaler`, `cloth_hair_renderer`, `atmosphere_renderer`)**:
  - 4-backend temporal upscaler (`NativeTSR+RCAS`, live `libnvidia-ngx.so.1` NVIDIA DLSS probe, AMD FidelityFX FSR 2/3, Intel XeSS, plus plugin upscalers) with hardware reactive & transparency masks, Halton jitter phases & mip LOD bias, native-resolution HUD preservation, zero-ghosting history resets on camera cuts/scene transitions, and honest probe reporting in `HardwareFeatureReport`.
  - XPBD GPU compute cloth (`cloth_sim.comp`, skeletal bone pinning, body capsule collision, wind/drag) and Marschner-shaded hair strands (`hair_sim.comp`, `hair_strand.vert/.frag`) with dynamic RT BLAS refits and full save-game persistence.
  - Hillaire 2020 physical sky-atmosphere LUTs (`atmo_transmittance.comp`, `atmo_multiscatter.comp`, `atmo_skyview.comp`, `atmo_aerial.comp`) + temporally reprojected multi-scattering volumetric clouds (`volumetric_clouds.comp`) with ground cloud-shadow projection and `.stseq` v2 `atmosphere_track` animation.
- **Visual Gameplay Blueprints, `.stmat` v2 Materials & `.stseq` v2 Cinematics (`blueprint_graph`, `material_graph`, `sequence`, `stratum_editor`, `stratum_mcp`)**:
  - `.stbp` typed visual execution/data DAGs compiled cleanly to `ScriptVm` register bytecode with source maps, live breakpoints/variable watch debugger, interactive `[Blueprint]` Editor panel, and `blueprint.inspect`/`blueprint.edit`/`blueprint.compile` MCP tools.
  - `.stmat` v2 Visual Material Graphs with exposed zero-recompile runtime parameter overrides, GLSL line-to-node provenance mapping, node-mapped compile diagnostics, solo-node false-color previews, clean-room SPIR-V complexity analyzer (ALU/SFU/tex/branch/VGPR heatmaps), and CLI/MCP/Editor debugging (`stratum material-debug`, MCP `material.inspect`/`material.debug`).
  - `.stseq` v2 Production Cinematic Sequencer with Hermite/Bezier curve tracks, Crane/LookAt/CrossBlend camera rigs, camera shake, DOF/letterbox/fade post-process tracks, subtitles, material parameter & anim blend tracks, Editor `[Timeline]`/`[Curve Editor]`, MCP `sequence.inspect`/`sequence.edit`, and deterministic offline PNG export (`stratum render-sequence`).
- **Multi-Backend RHI, Multi-GPU Selection & SSA/CFG Cross-Shader Compiler (`stratum_rhi_core`, `vk_device`, `gl_rhi_backend`, `software_rhi_backend`, `d3d12_rhi_backend`, `metal_rhi_backend`, `wgpu_rhi_backend`)**:
  - Pure-CPU `stratum_rhi_core` (`0` Vulkan/SDL3/GL link deps) housing `IRhiDevice`, backend capability & 13-track `HardwareFeatureReport`, `ShaderCrossCompiler` (binary SPIR-V reflector + real SSA/CFG body decompiler targeting `GLSL 460`/`410`, `HLSL SM 6.0`, `MSL 2.3`, `WGSL` with STSC v2 cache; 87/87 unique SPIR-V shaders, 261/261 total `.spv` artifacts passing `spirv-val --target-env vulkan1.3`), pure-CPU `BackendFramePlan` validator, CPU `SoftwareRhiBackend` PBR rasterizer (normal/ORM/emissive maps, 4-bone skinning, particles, terrain, SDF UI), and `WgpuRhiBackend` (WGSL bind-group/pipeline planner + Emscripten/Dawn + Software fallback).
  - Hardware-validated multi-GPU Vulkan 1.3/1.4 selection (`--gpu`, verified across discrete NVIDIA Blackwell & integrated AMD RADV under Khronos VVL 1.4.350 + SyncVal), dynamic `dlopen` OpenGL 4.6 Core / EGL 1.5 Surfaceless backend (`0` link-time GL/EGL deps), OS-guarded Direct3D 12 (SM 5.1/6.0) & Apple Metal (2.3/3.0) backends with always-compiled CPU translation helpers, and `PlatformCaps` across Linux, Windows, macOS, Android, iOS, and WebAssembly (multi-touch, gamepad dedup, HiDPI).

---

## 8. Production Engineering & Full 20-Rank Roadmap Architecture (Ranks 1–20)

- **Rank 1 & Rank 12 — Concurrent Revisioned Authoring, Atomic Rollback & Crash-Resilient Editor WAL (`scene_revision`, `recovery_journal`, `stratum_mcp_core`)**:
  - Content-addressed `SceneRevision` tokens (`MustBeAbsent` / `ExpectedRevision` / `ForceReplace`) backed by OS-kernel advisory `SceneFileLock` (`flock` + inode verification on POSIX, `LockFileEx` + file-ID verification on Win32, race-free stale-lock recovery) and durable fsync'd atomic temp-file swap (`os_atomic_replace_file`), supporting `fail` / 3-way `merge` / `force` conflict policies across CLI, Editor, and MCP.
  - All mutating MCP tools execute transactionally: if disk persistence fails, in-memory `SceneDocument`, `UndoStack`, and `SceneRevision` roll back bit-for-bit cleanly.
  - `editor::RecoveryJournal` persists a CRC32-framed edit WAL (`edit.wal`), crash sentinel, kernel session lock, and periodic atomic `autosave.stscene` snapshots without mutating canonical scene files, supporting revision-aware 3-way crash recovery (`stratum recover`, MCP `editor.recovery_*`).
- **Rank 2 & Rank 8 — Canonical 3-Way Simulation Parity, Lossless `DET2` Saves, Resumable Replays & Multi-Hour Soak (`stratum_runtime_cpu`)**:
  - Standalone `EngineRuntime`, `EditorApp` Play mode, and MCP `AuthoringSession` all drive the single canonical pure-CPU `SimulationSession` pipeline, guaranteeing bit-identical `compute_simulation_state_hash()` outputs across 30/60/120/240 FPS and exact fixed-tick budgets (`set_target_tick`).
  - `load_from_slot()` stages full scene/subsystem restoration (including binary `DET2` v3 feature-bitmask lossless physics, character controller, motion matching, inertializer, IK, Rank 13 Retarget + Control Rig, Rank 14 Motion Warping, Rank 16 `WorldOriginState`, Rank 17 `DestructionEnv`, Rank 18 `.stvfx` multi-stage VFX graphs, AI, script/Blueprint, and `.stseq` v2 state) before committing, leaving the live runtime untouched on corrupt or mid-restore failures; `GameplaySoakHarness` verifies multi-hour (`864,000`-tick / 4.0-hour) RSS/tracked/VRAM/P99 stability with `live_bytes == 0`.
- **Rank 3 & Rank 11 — Declarative Component Reflection, Parallel ECS Scheduler & Large-Scale Impaired Multiplayer (`stratum_ecs`, `stratum_network`)**:
  - `TypeRegistry` provides declarative property metadata (type, range, enum, flags, defaults) for 20+ built-in components and host/plugin-registered components via `STRATUM_PLUGIN_API_VERSION = 1` additive extensions, driving Editor Inspector, serialization, and MCP `schema.components`; `SystemScheduler` compiles declared read/write access sets into TSan-verified parallel execution waves dispatched over `JobSystem`.
  - `ScaleLoadHarness` & `ReplicationServer` verify 64-client spatial AOI culling, multi-tier interest LODs, 100ms RTT lag compensation, zero-drop spatial shard handoffs, and hostile/blackout UDP recovery. `run_net_scale_load` returns a full report for failed runs as well; its `outcome` tells a missed tick-time limit (`too_slow`, with the slowest tick and the number of ticks over the limit) from a functional fault (`failed`, also when the run was cut short afterwards) and from a load that could not run to the end (`harness_error`).
- **Rank 5, Rank 6, Rank 7 & Rank 9 — Upscaling Failure-Recovery, Frame Debugger, Hardware Budgets & Zero-Hitch PSO Prewarming (`stratum_core`, `stratum_render`)**:
  - 4-backend temporal upscaling adds reactive/transparency masks plus failure recovery & circuit-breaker fallback telemetry. `UpscalerEvidence` reports four things separately, each as `passed`, `failed`, `unavailable` or `not_run`: the recovery logic with made-up errors (`simulated_recovery`), a vendor's own library starting on this GPU (`vendor_initialization`), that library upscaling frames (`vendor_dispatch`), and the fallback with its picture checked on a real GPU (`hardware_fallback_image`, from `verify_upscaler_on_gpu`). Test stand-ins never count as a vendor, and software Vulkan drivers never count as hardware.
  - Single-frame CPU/GPU Frame Debugger (`stratum frame-capture`, MCP `profiler.frame_capture` & `memory.snapshot`) records ordered `RenderGraph` passes, Sync2 barriers, draw/dispatch counts, aliasing savings, Chrome Trace JSON, and live memory leak diffs.
  - Hardware-fingerprinted budgets (`benchmarks/budgets/*.json`) enforce per-GPU P50/P95/P99, GPU time, RAM, VRAM, and `live_bytes == 0` gates, and fail closed when fewer than 30 frames (or 30 GPU-timed frames, for GPU limits) were actually measured; async PSO prewarming (`PipelinePrewarmManager` + `STPC` `VkPipelineCache` + `STSC` v2 `ShaderCache`) eliminates cold-to-warm synchronous compile stalls (`sync_compile_stalls == 0`).
- **Rank 10, Rank 13 & Rank 14 — SHA-256 Incremental Asset Cooking, Cross-Skeleton IK Retargeting, Control Rig & Motion Warping (`stratum_assets`, `stratum_animation_core`)**:
  - Content-addressed SHA-256 `AssetDependencyGraph` + incremental `AssetCooker` tracks transitive dependencies across `.stscene`, `.glb`, `.stmat`, `.stanim`, `.stvfx`, and `.stpcg` assets with 100% warm cache hits, paired with lossless Blender GLB 2.0 round-trip (`--preserve-overrides --diff-json`).
  - `animation::retarget_pose` retargets across disparate proportions/rest-poses (e.g., 2.1m Guardian T-pose -> 1.35m Ranger A-pose) into a 6-node `ControlRigInstance` DAG (`FabrikIK`, `TwoBoneIK`, `AimLookAt`, fixed-dt `SpringSecondary`, `FloorContactLock`, `TwistDistribution`), paired with `MotionWarper` (`ledge_vault`, dynamic melee gap-closer, synced paired finishers, shrine alignment).
- **Rank 15, Rank 16, Rank 17, Rank 18, Rank 19 & Rank 20 — Open-World PCG, LWC, Voronoi Destruction, `.stvfx` VFX, AI Gameplay Debugger & Collaborative Layers (`stratum_world`, `stratum_particles_core`, `stratum_runtime_cpu`)**:
  - **PCG (`.stpcg`)**: Deterministic `4 × 4 km` 5-biome terrain (hydraulic/thermal erosion, roads, rivers, towns, 19k+ Poisson-disc foliage/props, 16 baked streaming cells).
  - **LWC (`WorldCoord3`)**: Double-precision world coordinates with atomic floating-origin rebasing synchronized across ECS, Physics, NavMesh, Particles/VFX, Audio, Destruction, WorldStreamer, and TAA camera velocity buffers.
  - **Voronoi Destruction & Env Interaction**: Deterministic Voronoi fracturing, BFS structural support collapse, live NavMesh obstacle breach carving, pooled physics debris, foliage bending stamps, and radial river/basin water surface ripples + displaced water meshes.
  - **`.stvfx` Multi-Stage VFX Graphs**: 3D curl-noise turbulence, physics/ground collision & death sub-emitters, camera-facing ribbons, instanced mesh particles, and atomic hot-reload preserving running state on parse/cycle errors.
  - **AI Gameplay Debugger (`.sttrace`)**: Deterministic tick-by-tick flight recorder, `stratum debug-trace --diff --why-failed --export-repro`, and zero-host-path portable repro bundles.
  - **Collaborative World Layers (`.stlayer`)**: Kernel-backed fine-grained cell/entity lock leases, optimistic CAS commits, 3-way field merges with provenance tracking, and automatic live composition inside `WorldStreamer`.
- **Unified MCP, Quality Gates, Relocatable SDK & Flagship 4×4 km Vertical Slice (`stratum_mcp`, `stratum_cli`, `samples/aether_frontiers/`)**:
  - Stdio JSON-RPC 2.0 MCP Server exposes **43 built-in structured tools** + dynamic plugin tools across all 20 roadmap ranks.
  - Relocatable `cmake --install` SDK (`cmake/StratumInstall.cmake`, `$ORIGIN`-relative `stratum` CLI in both GPU & pure-CPU builds, plus `stratum_stage_plugin` / `stratum_stage_runtime_shaders` / `stratum_generate_launchers`) powers three standalone games (`samples/aether_frontiers/` 4×4 km flagship vertical slice, `samples/aether_citadel/`, and `samples/solaris_vanguard/`), verified by **106 automated CTest suites (`80` CPU-only)**, 22 checked-in PNG visual regression goldens (`stratum visual-test --sync-validation`), dual-GPU Khronos VVL 1.4.350 + SyncVal, 4.0-hour `864,000`-tick stability soak, and 4-stage pure-CPU `DeployVerifier` (`stratum deploy verify --relocate`).
  - Player-controlled mode of Aether Frontiers (`samples/aether_frontiers/src/player_*.hpp`, `obstacle_map.hpp`), the default when a window opens. `PlayerMode` holds the rules (movement, camera, melee, enemies, objectives) as plain data that is advanced once per fixed tick and stored in saved games; `PlayerControls` maps devices to its input; `PlayerSession` shows the state in the ECS world, the HUD and the effects. A test player (`--player-bot`) only produces input, so the automated runs go through the same controls, menu, save and replay code as a person. The scripted showcase run is unchanged and is used by the headless checks.
