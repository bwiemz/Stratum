# Stratum Human Quickstart Guide

This guide walks you through creating, inspecting, modifying, validating, building, and running a multi-object 3D Stratum project with C++23 gameplay logic—and compares the steps and boilerplate directly against Unreal Engine 5.9.

---

## Prerequisites

Make sure Stratum is cloned, configured, and built (from your Stratum checkout directory, e.g. `export STRATUM_ROOT="$PWD"`):

```bash
git clone https://github.com/bwiemz/Stratum.git
cd Stratum
export STRATUM_ROOT="$PWD"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Required host tools: C++23 compiler (`clang++` or `g++`), `cmake >= 3.25`, `ninja`, `glslc`, Vulkan 1.3/1.4 driver (`libvulkan.so.1`), and `SDL3` (for windowed mode; headless mode requires no display server).

Let `STRATUM_CLI="$STRATUM_ROOT/build/src/cli/stratum"` and `STRATUM_BUILD="$STRATUM_ROOT/build"`.

---

## Step 1: Create a Project (`stratum init`)

Scaffold a complete, buildable C++23 + `.stscene` project in one command:

```bash
$STRATUM_CLI init /tmp/my_arena --name MyArena
cd /tmp/my_arena
```

`stratum init` generates:
- `CMakeLists.txt` — discovers Stratum via `find_package(Stratum CONFIG REQUIRED)` and links `Stratum::Engine`
- `src/main.cpp` — loads `scenes/main.stscene`, wires `ecs::World`, `assets::AssetRegistry`, `physics::PhysicsWorld`, `render::Renderer`, and `platform::InputSystem` (supporting `--headless`, `--windowed`, `--frames <N>`, and `--dump-ppm <path>`)
- `scenes/main.stscene` — starter 3D scene with `MainCamera`, `Sun` directional light, static `Ground` plane, dynamic `PlayerCrate`, and dynamic `Orb`

---

## Step 2: Inspect the Scene (`stratum inspect`)

View the scene's entities, transforms, meshes, physics bodies, and validation status in plain text:

```bash
$STRATUM_CLI inspect scenes/main.stscene
```

Output includes:
- Scene name and `Validation: OK`
- Camera, light, and entity counts (meshes + physics bodies)
- Each entity's parent, `pos`, `mesh`, and `physics` body type

For machine-readable output, add `--json`:

```bash
$STRATUM_CLI inspect scenes/main.stscene --json
```

---

## Step 3: Modify the Multi-Object 3D Scene (`stratum add` / `set` / `remove`)

Add new 3D objects with PBR materials and rigid-body physics, tweak existing transforms/materials, or remove entities—all directly from the CLI or by editing `scenes/main.stscene` in your text editor:

```bash
# Add a dynamic metallic pillar and a static ramp
$STRATUM_CLI add scenes/main.stscene \
  --name Pillar_A \
  --pos -2.5,1.5,0 \
  --scale 0.8,3.0,0.8 \
  --mesh proc://cylinder \
  --albedo 0.75,0.78,0.85 \
  --metallic 0.9 \
  --roughness 0.25 \
  --body dynamic \
  --shape box \
  --mass 4.0 \
  --half-extents 0.4,1.5,0.4

# Add a child glowing beacon attached to PlayerCrate
$STRATUM_CLI add scenes/main.stscene \
  --name CrateBeacon \
  --parent PlayerCrate \
  --pos 0,0.7,0 \
  --scale 0.35,0.35,0.35 \
  --mesh proc://sphere \
  --albedo 0.2,0.9,1.0 \
  --emissive 2.0

# Adjust PlayerCrate color and height
$STRATUM_CLI set scenes/main.stscene PlayerCrate albedo 0.95,0.42,0.12
$STRATUM_CLI set scenes/main.stscene PlayerCrate pos 0,2.5,0

# Remove an object if no longer needed (children are cleanly detached)
$STRATUM_CLI add scenes/main.stscene --name TempBox --mesh proc://cube
$STRATUM_CLI remove scenes/main.stscene TempBox
```

Validate the edited scene before building:

```bash
$STRATUM_CLI validate scenes/main.stscene
```

---

## Step 4: Pack Assets & Build C++ Gameplay

### 4a. Pack Scene Assets (`stratum build`)

`stratum build` validates the scene, resolves `proc://`, `.obj`, `.gltf`, and `.stmesh` meshes, writes compact binary `.stmesh` files (`24`-byte vertices), and emits `manifest.json` + a packed `main.stscene`:

```bash
$STRATUM_CLI build scenes/main.stscene --out dist_scene
```

### 4b. Add Custom C++23 Gameplay Logic (`src/main.cpp`)

In `src/main.cpp`, you already have direct access to `world`, `physics`, `input`, and `entity_map`. You can also construct or extend scenes programmatically in C++ using `stratum::scene::SceneBuilder`:

```cpp
#include "stratum/scene/scene_builder.hpp"

// Example: append a runtime obstacle or build an entire scene in C++
auto built = stratum::scene::SceneBuilder("ArenaRuntime")
    .settings({0.0f, -9.81f, 0.0f})
    .camera("MainCamera", {0.0f, 7.0f, 16.0f}, {0.0f, 1.0f, 0.0f})
    .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
    .entity("Floor").mesh("proc://plane").scale(30.0f, 1.0f, 30.0f).plane_physics()
    .entity("TargetBox").pos(0.0f, 1.0f, -3.0f).mesh("proc://cube")
        .pbr({0.9f, 0.3f, 0.2f}, 0.35f, 0.2f)
        .box_physics(stratum::ecs::BodyType::Dynamic, 2.0f)
    .build();
```

And drive physics + input inside your frame loop:

```cpp
input.begin_frame();
window.poll_events(input);

if (input.just_pressed(stratum::platform::ActionId::Jump)) {
    if (auto* rb = world.get<stratum::ecs::RigidBodyDescComponent>(player)) {
        physics.apply_impulse(rb->body_handle, stratum::Vec3(0.0f, 12.0f, 0.0f));
    }
}
physics.sync_from_ecs(world);
physics.step(1.0f / 60.0f);
physics.sync_to_ecs(world);
stratum::ecs::propagate_transforms(world);
```

### 4c. Compile the Project

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$STRATUM_BUILD
cmake --build build -j
```

---

## Step 5: Run & Verify

Run your compiled game either headless (for automated verification / CI) or in an interactive SDL3 Vulkan window:

```bash
# Headless verification with PPM frame capture
./build/MyArena --headless --frames 90 --dump-ppm build/frame90.ppm

# Interactive windowed mode
./build/MyArena --windowed

# Or run any .stscene directly without writing C++ via the unified CLI:
$STRATUM_CLI run scenes/main.stscene --headless --frames 90 --dump-ppm build/cli_frame.ppm
```

---

## Side-by-Side Comparison: Stratum vs. Unreal Engine 5.9

Goal: **Create a project, build a multi-object 3D scene with PBR + physics + hierarchy, modify it, add C++ input/physics gameplay logic, compile, and run a deterministic verification pass.**

| Task | Stratum | Unreal Engine 5.9 |
|---|---|---|
| **1. Project setup** | `stratum init my_arena` (1 CLI call, `< 10 ms`, `182` LOC total across `CMakeLists.txt` / `src/main.cpp` / `scenes/main.stscene`) | Launch Unreal Editor / Project Browser, wait for shader/editor init, create `.uproject` + `Target.cs` + `Build.cs` + GameMode/PlayerController/Pawn classes |
| **2. Multi-object 3D scene** | Readable `scenes/main.stscene` or `stratum add ...` CLI commands; diffable in Git | Binary `.umap` + `.uasset` files edited via GUI Viewport/Details panels or Editor Python Scripting plugin |
| **3. Inspect scene state** | `stratum inspect scenes/main.stscene [--json]` (instant, zero GUI) | Must boot Unreal Editor or write an Editor Utility / Python script to dump `AActor` transforms & components |
| **4. Modify properties** | `stratum set <scene> <entity> <key> <value>` or 1-line text edit | Open level in UE Editor, select actor, edit Details panel, save binary `.umap` |
| **5. Gameplay logic boilerplate** | ~30 LOC in `main.cpp` (`InputSystem` + `PhysicsWorld::apply_impulse` + `World::get`) | `UCLASS` / `GENERATED_BODY` macros, `Build.cs` module deps (`EnhancedInput`), Input Action + Input Mapping Context `.uasset`s, GameMode assignment |
| **6. Build & deterministic run** | `cmake --build build` (~1–2s incremental) -> `./build/MyArena --headless --frames 90 --dump-ppm out.ppm` | UnrealBuildTool + Live Coding / Cook + Package (`BuildCookRun`) for standalone runtime; headless deterministic verification requires Movie Render Queue / Automation Test harness |
