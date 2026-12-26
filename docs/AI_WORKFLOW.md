# Stratum AI-Agent Authoring Workflow

Stratum is designed so AI agents can **create, inspect, modify, validate, build, and verify** complete 3D scenes and C++23 gameplay loops deterministically from a terminal—without launching a GUI editor, parsing binary asset blobs, or running external helper scripts.

---

## Core Design Principles for Agents

1. **Zero-GUI Text & JSON First**: Every scene is a plain-text `.stscene` file with a lossless 1:1 JSON representation (`stratum inspect --json`, `scene_to_json`, `scene_from_json`). When visual inspection or interactive gizmo editing is desired, `stratum editor [scene.stscene]` provides live bidirectional `.stscene` disk sync without locking scenes into binary blobs.
2. **Deterministic CLI Mutations**: `stratum add`, `stratum set`, and `stratum remove` parse, validate, and re-serialize `.stscene` atomically, rejecting invalid parent references, cycles, non-positive scales/masses, or unknown URIs before saving.
3. **Headless End-to-End Verification**: `stratum run`, `stratum editor`, `orbital_foundry`, and `stratum init` projects all support `--headless --frames <N> --dump-ppm <path>` with zero `DISPLAY`, `WAYLAND_DISPLAY`, or audio daemon required.
4. **Deterministic Synthetic Input**: `stratum::platform::InputSystem::inject_action`, `inject_axis`, `inject_mouse_position`, `inject_mouse_button`, and `inject_text_input` let agents script exact frame-by-frame gameplay or editor UI inputs and assert physics/render outcomes.
5. **Fast AI-Friendly `.stscript` VM & Hot-Reload**: Agents can author readable `.stscript` / JSON action graphs compiled in `< 0.1 ms` with zero frame allocations and instant state-preserving hot-reload, or hot-reload native C++23 `.so` modules.

---

## 1. Agent Loop: Create -> Inspect -> Modify -> Validate -> Build -> Run

Assuming `STRATUM_ROOT` points to your Stratum checkout, `STRATUM_CLI="$STRATUM_ROOT/build/src/cli/stratum"`, and `STRATUM_BUILD="$STRATUM_ROOT/build"`:

### Step A — Scaffold Project

```bash
$STRATUM_CLI init /tmp/agent_arena --name AgentArena
```

### Step B — Inspect Scene State as JSON

```bash
$STRATUM_CLI inspect /tmp/agent_arena/scenes/main.stscene --json
```

`inspect --json` returns the full scene AST plus a `summary` block:

```json
{
  "name": "AgentArena",
  "settings": { "gravity": [0, -9.81, 0], "ambient": [0.08, 0.1, 0.14] },
  "cameras": [ ... ],
  "lights": [ ... ],
  "entities": [ ... ],
  "summary": {
    "camera_count": 1,
    "light_count": 1,
    "entity_count": 3,
    "mesh_count": 3,
    "physics_count": 3,
    "valid": true
  }
}
```

### Step C — Mutate Scene Deterministically

```bash
# Add a target stack and a parented beacon
$STRATUM_CLI add /tmp/agent_arena/scenes/main.stscene \
  --name TargetStack_01 \
  --pos 0,0.5,-4 \
  --mesh proc://cube \
  --albedo 0.9,0.25,0.2 \
  --roughness 0.35 \
  --metallic 0.1 \
  --body dynamic \
  --shape box \
  --mass 2.0 \
  --half-extents 0.5,0.5,0.5

$STRATUM_CLI add /tmp/agent_arena/scenes/main.stscene \
  --name TargetMarker \
  --parent TargetStack_01 \
  --pos 0,0.8,0 \
  --scale 0.3,0.3,0.3 \
  --mesh proc://sphere \
  --albedo 0.2,1.0,0.7 \
  --emissive 2.0

# Update properties via key/value
$STRATUM_CLI set /tmp/agent_arena/scenes/main.stscene TargetStack_01 pos 1.2,0.5,-4.0
$STRATUM_CLI set /tmp/agent_arena/scenes/main.stscene TargetStack_01 mass 3.5

# Validate explicitly
$STRATUM_CLI validate /tmp/agent_arena/scenes/main.stscene
```

### Step D — Pack Scene Assets (`stratum build`)

```bash
$STRATUM_CLI build /tmp/agent_arena/scenes/main.stscene --out /tmp/agent_arena/packed
```

Produces:
- `/tmp/agent_arena/packed/assets/*.stmesh`
- `/tmp/agent_arena/packed/main.stscene` (with `mesh` URIs rewritten to `assets/<name>_<id>.stmesh`)
- `/tmp/agent_arena/packed/manifest.json`

### Step E — Run Headless & Verify Framebuffer Output

```bash
# Quick direct scene execution via unified CLI (zero C++ compile needed for scene-only iteration)
$STRATUM_CLI run /tmp/agent_arena/packed/main.stscene \
  --headless --frames 60 --width 1280 --height 720 \
  --dump-ppm /tmp/agent_arena/scene_check.ppm

# Compile & run custom C++23 project
cmake -S /tmp/agent_arena -B /tmp/agent_arena/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$STRATUM_BUILD
cmake --build /tmp/agent_arena/build -j
/tmp/agent_arena/build/AgentArena --headless --frames 90 --dump-ppm /tmp/agent_arena/game_check.ppm
```

Verify the binary PPM (`P6`) output has valid dimensions (`1280 720`) and non-uniform RGB pixels, and confirm clean process exit (`0`).

---

## 2. Authoring Programmatically in C++23 (`SceneBuilder` + JSON + `InputSystem`)

### Fluent `SceneBuilder` API

```cpp
#include "stratum/scene/scene_builder.hpp"

auto doc = stratum::scene::SceneBuilder("ProceduralLevel")
    .settings({0.0f, -9.81f, 0.0f}, {0.09f, 0.11f, 0.16f})
    .camera("MainCamera", {0.0f, 10.0f, 20.0f}, {0.0f, 1.0f, 0.0f}, 55.0f, 0.1f, 500.0f, true)
    .light("Sun", {-0.45f, -1.0f, -0.35f}, {1.0f, 0.96f, 0.9f}, 3.8f)
    .entity("Floor")
        .scale(40.0f, 1.0f, 40.0f)
        .mesh("proc://plane")
        .pbr({0.25f, 0.28f, 0.32f}, 0.8f, 0.1f)
        .plane_physics({0.0f, 1.0f, 0.0f}, 0.0f, 0.2f, 0.8f)
    .entity("Crate")
        .pos(0.0f, 2.0f, 0.0f)
        .mesh("proc://cube")
        .pbr({0.85f, 0.35f, 0.18f}, 0.4f, 0.2f)
        .box_physics(stratum::ecs::BodyType::Dynamic, 2.0f, {0.5f, 0.5f, 0.5f})
    .build(); // runs validate_scene() automatically
```

### Lossless JSON Roundtrip

```cpp
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"

stratum::scene::JsonValue json = stratum::scene::scene_to_json(*doc);
std::string serialized = stratum::scene::dump_json(json, 2);
auto parsed_json = stratum::scene::parse_json(serialized);
auto roundtripped = stratum::scene::scene_from_json(*parsed_json);
```

### Deterministic Synthetic Input Injection

In headless tests, samples, or AI-driven simulation loops, drive gameplay through `stratum::platform::InputSystem`:

```cpp
input.begin_frame();
input.inject_action(stratum::platform::ActionId::MoveForward, frame >= 5 && frame <= 24);
input.inject_action(stratum::platform::ActionId::Boost, frame >= 10 && frame <= 22);
input.inject_action(stratum::platform::ActionId::Fire, frame == 18);
input.inject_axis(stratum::platform::AxisId::LookX, 0.25f);
```

See `samples/orbital_foundry/src/main.cpp` for a complete 120-frame deterministic gameplay script driving a rover, raycast targeting reticle, physics projectiles, and parented rotating orbital beacons.

---

## 3. Exact CLI Reference for Agents

### `stratum init <dir> [--name <name>]`
Scaffolds `CMakeLists.txt`, `src/main.cpp`, and `scenes/main.stscene`.

### `stratum inspect <scene.stscene> [--json]`
Inspects cameras, lights, entities, mesh/physics counts, and validation status.

### `stratum add <scene.stscene> --name <name> [flags]`
Supported flags:
- `--parent <name>`
- `--pos x,y,z` | `--rot x,y,z` | `--scale x,y,z`
- `--mesh <uri>` (`proc://cube|sphere|plane|capsule|cylinder|torus`, `file://...`, or path)
- `--visible true|false`
- `--albedo r,g,b[,a]` | `--metallic <f>` | `--roughness <f>` | `--emissive <f>`
- `--body static|dynamic|kinematic`
- `--shape box|sphere|capsule|plane`
- `--mass <f>` | `--half-extents x,y,z` | `--radius <f>` | `--half-height <f>`

### `stratum set <scene.stscene> <entity> <key> <value>`
Supported `<key>` values:
- Transform & hierarchy: `pos`, `rot`, `scale`, `parent` (`none`/`null` clears parent)
- Rendering: `mesh`, `visible`, `albedo`, `metallic`, `roughness`, `emissive`
- Physics: `body`, `shape`, `mass`, `restitution`, `friction`, `half_extents`, `radius`, `half_height`

### `stratum remove <scene.stscene> <entity>`
Deletes `<entity>` and clears `parent` on any child entities referencing it.

### `stratum validate <scene.stscene>`
Validates names, positive scale/mass/extents/FOV, clip planes, URI schemes, and cycle-free parent hierarchies.

### `stratum build <scene.stscene> [--out <dir>]`
Validates, packs meshes into `<out>/assets/*.stmesh`, writes `<out>/main.stscene` and `<out>/manifest.json` (`<out>` defaults to `<scene_dir>/build`).

### `stratum run <scene.stscene> [--headless] [--frames N] [--dump-ppm <path>] [--width W] [--height H] [--nextgen]`
Loads and runs a `.stscene` end-to-end with ECS, PhysicsWorld, InputSystem, Vulkan Renderer (optional `--nextgen` for bindless PBR, meshlets, GI/SSR, SSAO, bloom, TAA), and automatic Phase 2 `AnimationSystem`, `AudioSystem`, and `ScriptSystem` wiring when the scene defines `skeleton`, `audio`, or `script` bindings.

### `stratum editor [scene.stscene] [--headless] [--frames N] [--dump-ppm <path>] [--width W] [--height H] [--nextgen]`
Launches the native Vulkan+SDL3 visual scene editor (`EditorApp`) with 3D viewport picking, translate/rotate/scale gizmos, hierarchy/inspector panels, and live atomic `.stscene` disk sync (or runs deterministically offscreen with `--headless`).

### `stratum bench [--scene empty|dense|physics|nextgen|all] [--frames N] [--json <path>]`
Runs the standardized performance & memory benchmark suite in-process.
