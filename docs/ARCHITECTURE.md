# Stratum Engine Architecture

Stratum is built from scratch in **C++23** and **GLSL 460 (SPIR-V / Vulkan 1.3–1.4)** with zero copied open-source core code and zero external runtime scripts. Every subsystem sits on a strict acyclic dependency DAG designed for cache locality, deterministic memory accounting, and multi-core / GPU-driven throughput.

---

## 1. Subsystem Dependency DAG

```text
stratum_core
  ├── stratum_ecs           ──> stratum_core
  ├── stratum_platform      ──> stratum_core (private: SDL3::SDL3)
  ├── stratum_assets        ──> stratum_core
  ├── stratum_physics       ──> stratum_core, stratum_ecs
  ├── stratum_render        ──> stratum_core, stratum_ecs, stratum_assets, stratum_platform (private: dl)
  ├── stratum_animation     ──> stratum_core, stratum_ecs, stratum_assets, stratum_render
  ├── stratum_audio         ──> stratum_core, stratum_ecs (private: SDL3::SDL3)
  ├── stratum_scripting     ──> stratum_core, stratum_ecs, stratum_physics, stratum_platform, stratum_audio (private: dl)
  ├── stratum_network       ──> stratum_core, stratum_ecs, stratum_physics
  ├── stratum_scene         ──> stratum_core, stratum_ecs, stratum_assets
  │     └── stratum_scene_cli ──> stratum_scene
  ├── stratum_editor        ──> stratum_core, stratum_ecs, stratum_assets, stratum_scene, stratum_platform, stratum_render, stratum_physics
  ├── stratum_bench_lib     ──> core, ecs, platform, assets, scene, render, physics, animation, audio, scripting, network
  │     └── stratum_bench
  ├── orbital_foundry       ──> core, ecs, platform, assets, scene, render, physics, animation, audio
  └── stratum (stratum_cli) ──> stratum_scene_cli, platform, render, physics, animation, audio, scripting, network, editor, stratum_bench_lib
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
- Lock-free **Chase-Lev** `WorkStealingDeque` (`4096`-slot ring per `std::jthread` worker) + inline `48`-byte small-functor optimization in `JobNode` (avoids heap allocations for small lambdas).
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
  4. **`synchronization2` barrier batching** (`vkCmdPipelineBarrier2`).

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

- **Skeletal Animation & GPU Skinning (`stratum_animation`)**:
  - `load_gltf_skinned` decodes glTF 2.0/GLB skeletons (`<= 256` joints), `JOINTS_0`/`WEIGHTS_0`, and `LINEAR`/`STEP`/`CUBICSPLINE` animation clips.
  - `AnimationStateMachine` evaluates shortest-arc SLERP pose blending, additive layers, and crossfade transitions.
  - `GpuSkinningSystem` (`shaders/skinning.comp`) transforms rest `SkinnedVertex` (`48` bytes) directly into per-frame slices of `Renderer::vertex_buf_` via `Renderer::set_skinning_callback`, enabling multi-instance pose independence across both Shadow and PBR passes.
- **Visual Scene Editor (`stratum_editor`)**:
  - Zero-dependency native Vulkan+SDL3 immediate-mode UI (`UiCanvas` with embedded `8x8` procedural ASCII bitmap font) rendered via `Renderer::set_overlay_callback`, supporting `EditorConfig::headless = true` for deterministic CI verification.
  - `EditorViewport` (orbit/pan/fly + ray-OBB picking), `TransformGizmo` (`Translate`/`Rotate`/`Scale` 3D handles + snapping), Hierarchy & Inspector panels, and `LiveSceneSync` (atomic `.stscene` write + FNV-1a self-reload suppression + external hot-reload).
- **Spatial 3D Audio (`stratum_audio`)**:
  - Lock-free `256`-frame quantum mixer (`48 kHz` canonical rate), SPSC command ring, Woodworth spherical-head HRTF ITD/ILD binaural spatialization, inverse-clamped distance attenuation, Doppler pitch shift, RIFF/WAV + `audio://` procedural synth decoding, `16 KiB` SPSC `StreamingAudioSource` prefetching, and headless-safe SDL3 device refcounting.
- **Gameplay Scripting & Hot-Reload (`stratum_scripting`)**:
  - Native C++23 `.so` hot-reload (`ScriptModuleHost` with header-only C ABI `script_abi.hpp` preserving `MemoryTracker` isolation across DSO boundaries and serializing live instance state across reloads).
  - Compact register bytecode VM (`ScriptVm`) compiling readable `.stscript` rules and JSON action graphs with zero heap allocations during `execute_frame()`.
- **Multiplayer Networking (`stratum_network`)**:
  - Non-blocking POSIX UDP (`UdpTransport`) and deterministic `LoopbackTransport` with explicit little-endian wire packing, bounded reliable-ordered resend queue, delta-compressed `ReplicationServer` / `SnapshotInterpolator`, spatial cell `InterestManager`, and wrap-safe `PredictionController` rewind/replay reconciliation.
