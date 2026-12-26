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

### Supported CLI Flags

| Flag | Default | Description |
|---|---|---|
| `<input.gltf\|glb>` | *(required)* | Input `.gltf` or binary `.glb` file |
| `--out <dir>` | Input parent dir | Target project directory for cooked assets and `.stprefab`/`.stscene` |
| `--as prefab\|scene` | `prefab` | Emit a reusable `.stprefab` or a standalone `.stscene` (schema v2) |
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
    textures/<Name>_orm_mat<M>.sttex (+ .stmeta)
    rigs/<Name>.glb (+ .stmeta, emitted when skins are present)
```

## 2. PBR Materials & Automatic ORM Packing

Stratum's PBR pipeline uses a single linear **ORM** texture:

| Channel | Meaning | glTF 2.0 Source | Default When Omitted |
|---|---|---|---|
| **R** | Ambient Occlusion | `occlusionTexture.r` (modulated by `strength`) | `1.0` (`255`) |
| **G** | Roughness | `metallicRoughnessTexture.g` | `1.0` (`255`) |
| **B** | Metallic | `metallicRoughnessTexture.b` | `0.0` (`0`) |
| **A** | Unused | — | `1.0` (`255`) |

- `baseColorTexture` and `emissiveTexture` are imported as **sRGB**.
- `normalTexture` and packed **ORM** textures are imported as **Linear** (`srgb = false`).
- If `occlusionTexture` and `metallicRoughnessTexture` have different resolutions, Stratum resamples them smoothly via bilinear interpolation to `max(w1, w2) x max(h1, h2)` before packing.
- `alphaMode` (`OPAQUE` / `MASK` / `BLEND`), `alphaCutoff`, `doubleSided`, and `KHR_materials_emissive_strength` are preserved automatically.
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

## 4. Installing & Using the Blender Addon (`tools/blender/stratum_bridge.py`)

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
