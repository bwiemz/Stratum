# Stratum Scene & Asset Schema Reference

This document specifies Stratum's `.stscene` declarative DSL, lossless JSON representation, `SceneBuilder` C++23 API, and `.stmesh` binary mesh format.

---

## 1. `.stscene` Declarative Grammar

`.stscene` is a human-readable, diffable text format parsed by `stratum::scene::parse_stscene` (`include/stratum/scene/scene.hpp`, `src/scene/scene.cpp`).

### Lexical Rules

- **Whitespace & Commas**: Spaces, tabs, newlines, and optional `,` separators between fields or top-level declarations are ignored.
- **Comments**: `# line comment`, `// line comment`, and `/* block comment */`.
- **Identifiers**: `[A-Za-z_][A-Za-z0-9_-]*` (used for keywords, field keys, and unquoted enums like `directional`, `dynamic`, `box`).
- **Strings**: Double-quoted `"..."` supporting `\"`, `\\`, `\n`, `\r`, `\t`.
- **Vectors**: `[x, y, z]` (3 floats) or `[r, g, b, a]` (3 or 4 floats for `albedo`).
- **Units & Coordinate System**: Right-handed world space (`+X` right, `+Y` up, `-Z` forward), meters for positions/extents, **degrees** for `rot` (Euler XYZ) and `fov`.

### Top-Level Structure

```stscene
scene "<SceneName>" {
  settings { gravity: [0, -9.81, 0], ambient: [0.08, 0.10, 0.14] }

  camera "<CameraName>" {
    pos: [0, 8, 18], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 500, primary: true
  }

  light "<LightName>" {
    type: directional, dir: [-0.45, -1.0, -0.35], color: [1.0, 0.96, 0.90], intensity: 3.8
  }

  entity "<EntityName>" {
    parent: "<ParentEntityName>"
    pos: [0, 2, 0], rot: [0, 0, 0], scale: [1, 1, 1]
    mesh: "proc://cube"
    visible: true
    material: {
      albedo: [0.85, 0.32, 0.18], roughness: 0.35, metallic: 0.15, emissive: 0, flags: 0,
      albedo_tex: "tex://checker", normal_tex: "tex://brick_normal", orm_tex: "tex://grid_orm"
    }
    physics: {
      body: dynamic, mass: 2.0, shape: box, half_extents: [0.5, 0.5, 0.5],
      restitution: 0.25, friction: 0.6, linear_damping: 0.05, angular_damping: 0.05
    }
    skeleton: { uri: "assets/hero.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
    audio: { uri: "audio://sine/220", volume: 0.5, pitch: 1.0, min_distance: 1.0, max_distance: 40.0, looping: true, spatial: true, playing: true, streamed: false }
    script: { uri: "scripts/mover.stscript", kind: "vm", enabled: true }
    network: { net_id: 1, owner_client_id: 0, interest_radius: 100.0, authority: 0, replicated: true }
  }
}
```

### Block & Field Reference

| Block | Field | Type | Default | Constraints |
|---|---|---|---|---|
| `settings` | `gravity` | `float[3]` | `[0, -9.81, 0]` | World gravity (m/s^2) |
| `settings` | `ambient` | `float[3]` | `[0.08, 0.10, 0.14]` | Hemisphere ambient RGB |
| `camera` | `pos` | `float[3]` | `[0, 5, 12]` | Camera position |
| `camera` | `look_at` | `float[3]` | `[0, 0, 0]` | Target point |
| `camera` | `fov` | `float` | `60` | `0 < fov < 180` (degrees) |
| `camera` | `near` | `float` | `0.1` | `near > 0` |
| `camera` | `far` | `float` | `500` | `far > near` |
| `camera` | `primary` | `bool` | `true` | Active camera flag |
| `light` | `type` | `string/ident` | `directional` | Light type |
| `light` | `dir` | `float[3]` | `[-0.4, -1.0, -0.3]` | Non-zero direction vector |
| `light` | `color` | `float[3]` | `[1, 1, 1]` | Linear RGB color |
| `light` | `intensity` | `float` | `3.0` | `intensity >= 0` |
| `entity` | `parent` | `string` | `""` | Must reference another entity; cycles forbidden |
| `entity` | `pos` | `float[3]` | `[0, 0, 0]` | Local position |
| `entity` | `rot` | `float[3]` | `[0, 0, 0]` | Local Euler XYZ (degrees) |
| `entity` | `scale` | `float[3]` | `[1, 1, 1]` | Strictly positive (`sx, sy, sz > 0`) |
| `entity` | `mesh` | `string` | `""` | `proc://...`, `file://...`, or path (`.obj`, `.gltf`, `.stmesh`) |
| `entity` | `visible` | `bool` | `true` | Render visibility |
| `material` | `albedo` | `float[3..4]` | `[1, 1, 1, 1]` | Linear RGBA base color |
| `material` | `roughness` | `float` | `0.5` | `[0, 1]` |
| `material` | `metallic` | `float` | `0.0` | `[0, 1]` |
| `material` | `emissive` | `float` | `0.0` | `>= 0` |
| `material` | `flags` | `uint32` | `0` | Material bitflags |
| `material` | `albedo_tex` | `string` | `""` | Optional `tex://...`, `file://...`, or `.sttex`/`.png`/`.tga`/`.ppm` path |
| `material` | `normal_tex` | `string` | `""` | Optional tangent-space normal map URI |
| `material` | `orm_tex` | `string` | `""` | Optional AO/Roughness/Metallic packed texture URI |
| `material` | `emissive_tex` | `string` | `""` | Optional emissive texture URI |
| `skeleton` | `uri` | `string` | `""` | Non-empty glTF/GLB skeletal asset URI (`file://...` or path); also accepts string shorthand `skeleton: "path.gltf"` |
| `skeleton` | `clip` | `uint32` | `0` | Initial animation clip index |
| `skeleton` | `speed` | `float` | `1.0` | Playback speed (`>= 0`) |
| `skeleton` | `playing` / `looping` | `bool` | `true` / `true` | Playback flags |
| `audio` | `uri` | `string` | `""` | `audio://sine[/freq]`, `audio://pulse[/freq]`, `audio://noise`, `file://...`, or `.wav` path; also accepts string shorthand |
| `audio` | `volume` / `pitch` | `float` | `1.0` / `1.0` | `volume >= 0`, `pitch > 0` |
| `audio` | `min_distance` / `max_distance` | `float` | `1.0` / `50.0` | `min_distance > 0`, `max_distance > min_distance` |
| `audio` | `looping` / `spatial` / `playing` / `streamed` | `bool` | `false`/`true`/`true`/`false` | Spatialization & streaming flags |
| `script` | `uri` | `string` | `""` | `.stscript`, `.json`, or native `.so` path (`file://...` or path); also accepts string shorthand |
| `script` | `kind` | `string/ident` | `""` | Optional `"vm"` \| `"module"` \| `"native"` \| `"stscript"` (auto-detected from `.so` if omitted) |
| `script` | `enabled` | `bool` | `true` | Active flag |
| `network` | `net_id` / `owner_client_id` | `uint32` | `0` / `0` | Replicated network identity and owning client ID |
| `network` | `interest_radius` | `float` | `100.0` | Spatial interest radius (`> 0`) |
| `network` | `authority` / `replicated` | `uint8` / `bool` | `0` / `true` | Replication authority and active flag |
| `physics` | `body` | `ident/string` | `dynamic` | `static` \| `dynamic` \| `kinematic` |
| `physics` | `shape` | `ident/string` | `box` | `box` \| `sphere` \| `capsule` \| `plane` |
| `physics` | `mass` | `float` | `1.0` | `> 0` for `dynamic`; `>= 0` otherwise |
| `physics` | `restitution` | `float` | `0.2` | Bounciness `[0, 1]` |
| `physics` | `friction` | `float` | `0.6` | Coulomb friction coefficient |
| `physics` | `linear_damping` | `float` | `0.05` | Linear velocity damping |
| `physics` | `angular_damping` | `float` | `0.05` | Angular velocity damping |
| `physics` | `half_extents` | `float[3]` | `[0.5, 0.5, 0.5]` | Required `> 0` when `shape: box` |
| `physics` | `radius` | `float` | `0.5` | Required `> 0` when `shape: sphere` or `capsule` |
| `physics` | `half_height` | `float` | `0.5` | Required `> 0` when `shape: capsule` |
| `physics` | `plane_normal` | `float[3]` | `[0, 1, 0]` | Non-zero when `shape: plane` |
| `physics` | `plane_offset` | `float` | `0.0` | Signed offset along normal |

### Supported Procedural Mesh, Texture & Audio URIs

- **Meshes**: `proc://cube`, `proc://sphere`, `proc://plane`, `proc://capsule`, `proc://cylinder`, `proc://torus`
- **Textures**: `tex://white`, `tex://flat_normal`, `tex://default_orm`, `tex://checker`, `tex://grid_orm`, `tex://brick_normal`
- **Audio**: `audio://sine`, `audio://sine/<freq_hz>`, `audio://pulse`, `audio://pulse/<freq_hz>`, `audio://noise`

---

## 2. JSON Schema & Lossless Roundtrip

`stratum::scene::scene_to_json(const SceneDocument&)` and `scene_from_json(const JsonValue&)` provide an exact 1:1 roundtrip. `stratum inspect <scene.stscene> --json` emits this structure plus a `summary` object:

```json
{
  "name": "OrbitalFoundry",
  "settings": {
    "gravity": [0, -9.81, 0],
    "ambient": [0.09, 0.11, 0.16]
  },
  "cameras": [
    {
      "name": "MainCamera",
      "pos": [0, 11, 22],
      "look_at": [0, 1.5, 0],
      "fov": 55,
      "near": 0.1,
      "far": 500,
      "primary": true
    }
  ],
  "lights": [
    {
      "name": "Sun",
      "type": "directional",
      "dir": [-0.45, -1, -0.35],
      "color": [1, 0.96, 0.9],
      "intensity": 3.8
    }
  ],
  "entities": [
    {
      "name": "Crate_01",
      "parent": "",
      "pos": [-3.4, 0.45, -1],
      "rot": [0, 0, 0],
      "scale": [0.9, 0.9, 0.9],
      "mesh": "proc://cube",
      "visible": true,
      "material": {
        "albedo": [0.85, 0.28, 0.2, 1],
        "roughness": 0.42,
        "metallic": 0.15,
        "emissive": 0,
        "flags": 0
      },
      "physics": {
        "body": "dynamic",
        "mass": 2,
        "shape": "box",
        "half_extents": [0.45, 0.45, 0.45],
        "radius": 0.5,
        "half_height": 0.5,
        "plane_normal": [0, 1, 0],
        "plane_offset": 0,
        "restitution": 0.2,
        "friction": 0.7,
        "linear_damping": 0.05,
        "angular_damping": 0.05
      }
    }
  ],
  "summary": {
    "camera_count": 1,
    "light_count": 1,
    "entity_count": 1,
    "mesh_count": 1,
    "physics_count": 1,
    "valid": true
  }
}
```

---

## 3. Fluent C++23 `SceneBuilder` API (`include/stratum/scene/scene_builder.hpp`)

```cpp
namespace stratum::scene {

class SceneBuilder {
public:
    explicit SceneBuilder(std::string_view scene_name = "Untitled");

    SceneBuilder& settings(Float3 gravity, Float3 ambient = {0.08f, 0.10f, 0.14f});
    SceneBuilder& gravity(Float3 g);
    SceneBuilder& ambient(Float3 a);

    SceneBuilder& camera(std::string_view name, Float3 pos, Float3 look_at,
                         float fov_deg = 60.0f, float near_z = 0.1f,
                         float far_z = 500.0f, bool primary = true);

    SceneBuilder& light(std::string_view name, Float3 dir,
                        Float3 color = {1.0f, 1.0f, 1.0f},
                        float intensity = 3.0f,
                        std::string_view type = "directional");

    SceneBuilder& entity(std::string_view name);
    SceneBuilder& parent(std::string_view parent_name);
    SceneBuilder& pos(Float3 p);
    SceneBuilder& pos(float x, float y, float z);
    SceneBuilder& rot(Float3 euler_deg);
    SceneBuilder& rot(float rx_deg, float ry_deg, float rz_deg);
    SceneBuilder& scale(Float3 s);
    SceneBuilder& scale(float sx, float sy, float sz);
    SceneBuilder& scale(float uniform);
    SceneBuilder& visible(bool v);
    SceneBuilder& mesh(std::string_view uri);

    SceneBuilder& pbr(Float3 albedo, float roughness = 0.5f,
                      float metallic = 0.0f, float emissive = 0.0f);
    SceneBuilder& material(const SceneMaterial& mat);

    SceneBuilder& physics(const ScenePhysics& phys);
    SceneBuilder& box_physics(ecs::BodyType body = ecs::BodyType::Dynamic,
                              float mass = 1.0f,
                              Float3 half_extents = {0.5f, 0.5f, 0.5f},
                              float restitution = 0.2f, float friction = 0.6f);
    SceneBuilder& sphere_physics(ecs::BodyType body = ecs::BodyType::Dynamic,
                                 float mass = 1.0f, float radius = 0.5f,
                                 float restitution = 0.2f, float friction = 0.6f);
    SceneBuilder& capsule_physics(ecs::BodyType body = ecs::BodyType::Dynamic,
                                  float mass = 1.0f, float radius = 0.5f,
                                  float half_height = 0.5f,
                                  float restitution = 0.2f, float friction = 0.6f);
    SceneBuilder& plane_physics(Float3 normal = {0.0f, 1.0f, 0.0f},
                                float offset = 0.0f,
                                float restitution = 0.2f, float friction = 0.6f);

    [[nodiscard]] Result<SceneDocument> build() const;
    [[nodiscard]] const SceneDocument& document() const noexcept;
    [[nodiscard]] SceneDocument take_document() noexcept;
};

}
```

Use `stratum::scene::instantiate_scene(doc, world, asset_registry, base_dir)` to populate an `ecs::World` and `assets::AssetRegistry` from a validated `SceneDocument`. For Phase 2 decoupling, `EntityMap` records `skeleton_bindings`, `audio_bindings`, and `script_bindings` (`SceneResourceBinding` vectors) so `stratum run`, `EditorApp`, and game loops resolve them via `AnimationSystem`, `AudioSystem`, and `ScriptSystem` without coupling `stratum_scene` to those libraries.

---

## 4. `.stmesh` Binary Mesh Format (`include/stratum/assets/mesh.hpp`)

Stratum packs meshes into a compact, GPU-ready binary format (`save_stmesh` / `load_stmesh`).

### `StMeshHeader` (64 Bytes Exact)

| Offset | Size | Field | Description |
|---|---|---|---|
| `0x00` | 4B | `magic` | `0x484D5453u` (`"STMH"` little-endian) |
| `0x04` | 4B | `version` | `1u` |
| `0x08` | 4B | `vertex_count` | Number of `PackedVertex` records |
| `0x0C` | 4B | `index_count` | Number of `uint32_t` triangle indices |
| `0x10` | 4B | `flags` | Reserved mesh flags (`0`) |
| `0x14` | 4B | `reserved` | Reserved (`0`) |
| `0x18` | 12B | `aabb_min[3]` | Local AABB minimum `(x, y, z)` |
| `0x24` | 12B | `aabb_max[3]` | Local AABB maximum `(x, y, z)` |
| `0x30` | 16B | `sphere[4]` | Bounding sphere `(cx, cy, cz, radius)` |

Following the 64-byte header:
1. `vertex_count * 24` bytes (`PackedVertex` array)
2. `index_count * 4` bytes (`uint32_t` index array)

### `PackedVertex` (24 Bytes Exact, `alignas(4)`)

| Offset | Size | Field | Encoding |
|---|---|---|---|
| `0x00` | 12B | `pos[3]` | `float[3]` local position |
| `0x0C` | 4B | `normal_oct` | Octahedral unit normal in `snorm16x2` (compatible with GLSL `unpackSnorm2x16`) |
| `0x10` | 4B | `tangent_oct` | Octahedral unit tangent in `snorm16x2` |
| `0x14` | 4B | `uv[2]` | `uint16_t[2]` IEEE-754 binary16 half-floats (compatible with GLSL `unpackHalf2x16`) |
