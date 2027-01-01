# Blender & glTF 2.0 / GLB Asset Workflow

Stratum natively imports standard **glTF 2.0 (`.gltf` + `.bin`/data URIs)** and binary **GLB (`.glb`)** files directly into cooked `.stmesh`, ORM-packed `.sttex`, `.stmeta` UUID sidecars, and reusable `.stprefab` or standalone `.stscene` (schema v2) files.

## 1. Quick Start — CLI Import (`stratum import`)

Import a Blender-exported `.glb` as a reusable prefab (default):

```bash
stratum import hero_prop.glb --out ./my_project --as prefab --name HeroProp
```

Import a full level blockout as a standalone scene (including cameras and `KHR_lights_punctual` lights), with GPU block compression:

```bash
stratum import level_blockout.glb --out ./my_project --as scene --compress bc3 --json
```

Import a file that holds many separate pieces, such as the houses and walls of a town, as one prefab per top-level object:

```bash
stratum import town.glb --out ./my_project/kit --as kit --name Town --compress bc1 --json
```

See [Model Kits](#4-model-kits---as-kit) for what this writes and how a procedural town uses it.

### Supported CLI Flags

| Flag | Default | Description |
|---|---|---|
| `<input.gltf\|glb>` | *(required)* | Input `.gltf` or binary `.glb` file |
| `--out <dir>` | Input parent dir | Target project directory for cooked assets and `.stprefab`/`.stscene` |
| `--as prefab\|scene\|kit` | `prefab` | Emit a reusable `.stprefab`, a standalone `.stscene` (schema v2), or one `.stprefab` per top-level object |
| `--name <Name>` | Input filename stem | Override output asset name |
| `--compress none\|bc1\|bc3\|bc5` | `none` | Optional GPU block compression (normal maps automatically use linear `BC5` when compression is enabled; RGB/ORM keep all 3 channels via `BC1`/`BC3`) |
| `--max-size <N>` | `0` (unlimited) | Optional maximum texture width/height cap |
| `--no-meta` | off | Skip `.stmeta` UUID sidecar generation |
| `--json` | off | Emit structured JSON import report (`output_path`, `output_uuid`, entity/mesh/texture/camera/light/skin counts) |

### Emitted Output Layout

```text
<out_dir>/
  <Name>.stprefab            # or <Name>.stscene (schema v2, persistent EntityIds)
  <Name>.stprefab.stmeta     # persistent AssetUuid sidecar
  assets/
    meshes/<Name>_m<M>_p<P>.stmesh (+ .stmeta)
    textures/<Name>_albedo_img<I>.sttex (+ .stmeta)
    textures/<Name>_normal_img<I>.sttex (+ .stmeta)
    textures/<Name>_emissive_img<I>.sttex (+ .stmeta)
    textures/<Name>_orm_mat<M>.sttex (+ .stmeta)   # one for all materials that use the same source images
    rigs/<Name>.glb (+ .stmeta, emitted when skins are present)
```

## 2. PBR Materials & Automatic ORM Packing

Stratum's PBR pipeline uses a single linear **ORM** texture:

| Channel | Meaning | glTF 2.0 Source | Default When Omitted |
|---|---|---|---|
| **R** | Ambient Occlusion | `occlusionTexture.r` (modulated by `strength`) | `1.0` (`255`) |
| **G** | Roughness | `metallicRoughnessTexture.g` | `1.0` (`255`) |
| **B** | Metallic | `metallicRoughnessTexture.b` × `metallicFactor` | `0.0` (`0`) |
| **A** | Unused | — | `1.0` (`255`) |

- glTF multiplies the metallic texture by `metallicFactor`, while Stratum's shaders use the larger of a material's `metallic` value and ORM **B**. The importer therefore puts the factor into the texture and sets `metallic` to `0`. The exporter does the reverse: it writes the factor `1` and raises **B** to the material's `metallic` value.
- `baseColorTexture` and `emissiveTexture` are imported as **sRGB**.
- `normalTexture` and packed **ORM** textures are imported as **Linear** (`srgb = false`).
- If `occlusionTexture` and `metallicRoughnessTexture` have different resolutions, Stratum resamples them smoothly via bilinear interpolation to `max(w1, w2) x max(h1, h2)` before packing.
- `alphaMode` (`OPAQUE` / `MASK` / `BLEND`), `alphaCutoff`, `doubleSided`, and `KHR_materials_emissive_strength` are preserved automatically.
- The Vulkan renderer draws only the front faces of opaque and masked materials, also when `doubleSided` is set. Give thin sheets such as cloth a back of their own.
- Missing vertex normals and tangents are generated automatically using smooth area-weighted normals and UV-gradient orthonormal tangents.

## 3. Coordinate System, Multi-Primitive Meshes & Reimport Stability

- **Coordinate System:** Stratum uses right-handed **+Y up**, meters (`1 unit = 1 m`), matching the glTF 2.0 specification. Keep **+Y Up** enabled when exporting from Blender.
- **Node Hierarchy & Multi-Primitive Meshes:** Full parent-child hierarchies (both TRS and 4x4 matrix transforms) are preserved. Nodes referencing meshes with multiple primitives/materials are split cleanly into deterministic child entities (`<Node>_prim0`, `<Node>_prim1`, ...).
- **Cameras & Lights:** Perspective cameras and `KHR_lights_punctual` (`directional`, `point`, `spot`) lights are extracted with world-space positions and orientations.
- **Skinned Rigs & Animations:** When a `.glb`/`.gltf` contains `skins`, Stratum copies the rig container into `assets/rigs/` and attaches a `skeleton` component so `AnimationSystem` plays skeletal clips directly.
- **Reimport Stability:** Re-running `stratum import` after editing a model in Blender:
  1. Preserves all existing `.stmeta` **Asset UUIDs**.
  2. Preserves all existing persistent **`EntityId`s** on matching entity paths, keeping prefab instance overrides intact.
  3. Writes `.stprefab` / `.stscene` atomically (temp file + rename) so `EditorApp`'s `LiveSceneSync` hot-reloads cleanly without partial reads.

## 4. Model Kits (`--as kit`)

A kit is one Blender file with many pieces side by side. Each top-level object, with everything parented to it, becomes `<ObjectName>.stprefab`. All pieces share one set of meshes and textures, which are named after the kit.

- **Origin:** a piece's own origin becomes the prefab's origin, wherever the piece stands in the file. Its rotation and scale are kept.
- **Names:** two pieces whose names differ only in upper and lower case are refused, because they would be one file on Windows and macOS.
- **Report:** the command lists the size of every piece. With `--json` it also gives `bounds_min` and `bounds_max`, measured from the piece's origin.
- **Limits:** cameras and lights are left out. `--preserve-overrides`, `--dry-run` and `--diff-json` are refused. Importing again overwrites the prefabs, with the same entity ids as before.

### Distant models

The engine makes two coarser versions of every mesh when it loads it, and draws them at a distance. You do not need to model them. A version is used only if it keeps the size of the surface and the direction of its faces:

- Rounded and finely divided shapes lose about half of their triangles at each step.
- Shapes made of thin bars and boards, such as timber framing and fences, keep most of them. If a model of this kind is large and appears often, build it with fewer parts.
- A mesh that fits into one cluster (124 triangles) is always drawn in full, because fewer triangles would not make it cheaper.

### Using a kit for the towns of a `.stpcg` world

A settlement can name models for its slots. Paths are relative to the `.stpcg` file, and `size` is the size of the model in metres:

```json
"kit": [
  { "kind": "house", "prefab": "kit/HouseGabled.stprefab", "size": [8.6, 9.31, 7.84] },
  { "kind": "house", "prefab": "kit/HouseLow.stprefab", "size": [10.6, 6.36, 7.34] },
  { "kind": "wall_segment", "prefab": "kit/TownWall.stprefab", "size": [2.2, 4.2, 8.0] }
]
```

- **Kinds:** `town_hall`, `house`, `market_stall`, `watchtower`, `wall_segment`, `gate`, `lantern` and `plaza_center`. Several pieces of one kind take turns. A kind without a piece keeps its plain box.
- **Placement:** a piece stands on the ground at its origin. `size` is its height above the ground, and its width and depth centred on the origin: twice the larger distance from the origin to either side.
- **Directions:** the front of a building looks along +Z, which is -Y in Blender. Walls and gates run along Z, with their outer side towards +X.
- **Scaling:** houses vary by about 6 % in size. Only the length of walls and gates is stretched to fit. A gate stands where a road crosses the town wall, and the ends of its span reach the middles of the two towers beside it.
- **Baking:** `stratum pcg-generate --spec <file.stpcg> --bake-cells --out <dir>` copies every file the kit needs into the baked world.

- **Overhang:** `size` is also the space the town keeps free. A piece may reach further, such as the paving around a well, when nothing needs to keep clear of it.

### Trees, grass and rocks of a `.stpcg` world

A scatter rule names one mesh and, optionally, one texture. Both can be files of a kit:

```json
{ "name": "PineTrees", "mesh_uri": "nature/assets/meshes/Nature_m0_p0.stmesh",
  "albedo_tex_uri": "nature/assets/textures/Nature_albedo_img0.sttex", "albedo": [1, 1, 1, 1] }
```

- A rule draws one mesh with one texture, so a plant needs its bark and its leaves in one picture and in one material.
- Parts of the picture with an alpha below 0.5 are cut out. Cook such a kit with `--compress bc3`, because `bc1` drops the alpha channel.
- With `"double_sided": false` only front faces are drawn. Set it for meshes that have faces on both sides.
- There are no levels of detail: every instance within `cull_distance_m` is drawn in full.

### Ground textures of a `.stpcg` world

The generator paints four kinds of ground: `grass`, `dirt`, `rock` and `snow`. Each can have a seamless texture:

```json
"ground": [
  { "kind": "grass", "albedo_tex_uri": "ground/assets/textures/Ground_albedo_img0.sttex", "tile_m": 4, "tint": [1, 1, 1], "roughness": 0.92 }
]
```

- `tile_m` is the size of one tile in metres. It is adjusted slightly so that a whole number of tiles fits into a streaming cell and no seam shows between cells.
- `tint` multiplies the texture. A kind without a texture keeps its plain colour.
- Cells that are too far away to be loaded are shown as a coarse mesh of their land in the plain colour of its ground, so choose textures of a similar average colour.
- Large light and dark patches repeat with every tile and look like a grid on open land. Even them out (`even_out` in `ground_kit.py`).

### Example: the world of Aether Frontiers

`samples/aether_frontiers/art/` builds five kits from scripts, without any picture or model files as sources: the town (`town_kit.py`), plants and rocks (`nature_kit.py`), the ground (`ground_kit.py`), the people (`folk_kit.py`) and the barricade, shrine and obelisk (`props_kit.py`). `cook_kit.sh` runs one of them and cooks the result into `samples/aether_frontiers/world/`:

```bash
samples/aether_frontiers/art/cook_kit.sh <town|nature|ground|folk|props> <blender> <stratum>
```

The scripts need [BlenderAgent](https://github.com/bwiemz/Ai_assisted_blender), whose Python package makes the houses, the watchtower, the rocks and the seamless textures. The cooked kits are part of the repository, so building the sample does not need Blender.

## 5. Installing & Using the Blender Addon (`tools/blender/stratum_bridge.py`)

Compatible with **Blender 4.x and 5.x** (pure Python stdlib + `bpy`, zero external packages).

### Installation
1. In Blender, open **Edit → Preferences → Add-ons**.
2. Click **Install from Disk...** (or **Install...** in Blender 4.0/4.1) and select `tools/blender/stratum_bridge.py`.
3. Enable **Import-Export: Stratum Engine Bridge**.
4. Press `N` in the **3D Viewport** and open the **Stratum** tab.

### Live Sync with Stratum Editor
1. Set **Stratum CLI** to your built `stratum` executable (e.g. `/path/to/Stratum/build/src/cli/stratum`).
2. Set **Project Dir** to your Stratum project directory (e.g. where `main.stscene` lives).
3. Choose **Import As: Prefab** (for props/characters instanced in a scene) or **Scene** (for full levels).
4. Click **Export & Import to Stratum** for a one-shot push, or toggle **Live Sync on Save**.
5. Run `stratum editor main.stscene` — every `Ctrl+S` in Blender exports a `.glb`, runs `stratum import`, and updates the `.stprefab`/`.stscene` atomically, triggering immediate hot-reload in the Stratum Editor viewport while preserving your prefab overrides!

### Material Readiness Check
Use **Check PBR / ORM Materials** in the Stratum N-panel before exporting to verify:
- Every material uses a **Principled BSDF** node.
- Normal textures route through a **Normal Map** node.
- Ambient Occlusion uses a `glTF Material Output` node when packing custom AO into ORM.
