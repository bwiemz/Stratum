# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Stratum Engine Contributors
"""
Stratum Engine Bridge — Blender 4.x / 5.x Addon

Provides one-click glTF 2.0 / GLB export and Stratum CLI asset import directly from
Blender's 3D Viewport N-panel ("Stratum"), plus optional Live Sync on save that
atomically updates `.stprefab` / `.stscene` files watched by Stratum's EditorApp
(`LiveSceneSync`) while preserving `.stmeta` UUIDs and persistent `EntityId`s.

Zero external Python dependencies: uses only the Python standard library and `bpy`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

bl_info = {
    "name": "Stratum Engine Bridge",
    "author": "Stratum Engine Contributors",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Stratum",
    "description": (
        "Export Blender scenes/selections to GLB and import directly into Stratum "
        "(.stmesh, ORM-packed .sttex, .stmeta UUIDs, .stprefab / .stscene) with Live Sync."
    ),
    "category": "Import-Export",
}

try:
    import bpy  # type: ignore[import-not-found]
    from bpy.app.handlers import persistent  # type: ignore[import-not-found]
    from bpy.props import (  # type: ignore[import-not-found]
        BoolProperty,
        EnumProperty,
        FloatProperty,
        IntProperty,
        PointerProperty,
        StringProperty,
    )
    from bpy.types import Operator, Panel, PropertyGroup  # type: ignore[import-not-found]

    HAS_BPY = True
except ImportError:
    bpy = None
    HAS_BPY = False


# ---------------------------------------------------------------------------
# Pure-Python helpers (testable both inside Blender and standalone)
# ---------------------------------------------------------------------------

VALID_TARGETS = ("prefab", "scene")
VALID_COMPRESSIONS = ("none", "bc1", "bc3", "bc5")


def sanitize_asset_name(raw: str, fallback: str = "BlenderAsset") -> str:
    """Convert an arbitrary Blender scene/object name into a Stratum-safe identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip())
    cleaned = cleaned.strip("_")
    return cleaned if cleaned else fallback


def resolve_stratum_cli(configured_path: str) -> str:
    """Resolve the `stratum` executable from user config, PATH, or common build dirs."""
    candidate = configured_path.strip()
    if candidate:
        expanded = os.path.expanduser(candidate)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        found = shutil.which(expanded)
        if found:
            return found
    found_default = shutil.which("stratum")
    return found_default if found_default else (candidate or "stratum")


def build_stratum_import_command(
    stratum_cli: str,
    glb_path: str | Path,
    out_dir: str | Path,
    target: str = "prefab",
    asset_name: str = "",
    compression: str = "none",
    max_size: int = 0,
    json_output: bool = True,
) -> list[str]:
    """Construct the exact argv list for `stratum import`."""
    if target not in VALID_TARGETS:
        raise ValueError(f"Unsupported Stratum import target: {target!r}")
    if compression not in VALID_COMPRESSIONS:
        raise ValueError(f"Unsupported Stratum compression format: {compression!r}")

    cmd = [
        str(stratum_cli),
        "import",
        str(glb_path),
        "--out",
        str(out_dir),
        "--as",
        target,
        "--compress",
        compression,
    ]
    if asset_name.strip():
        cmd.extend(["--name", sanitize_asset_name(asset_name)])
    if max_size > 0:
        cmd.extend(["--max-size", str(int(max_size))])
    if json_output:
        cmd.append("--json")
    return cmd


def build_gltf_export_kwargs(
    filepath: str | Path,
    *,
    export_selected: bool = False,
    y_up: bool = True,
    apply_modifiers: bool = True,
    export_cameras: bool = True,
    export_lights: bool = True,
    export_animations: bool = True,
    export_tangents: bool = True,
) -> dict[str, Any]:
    """Build Blender 4.x / 5.x compatible kwargs for `bpy.ops.export_scene.gltf`."""
    return {
        "filepath": str(filepath),
        "export_format": "GLB",
        "use_selection": bool(export_selected),
        "export_yup": bool(y_up),
        "export_apply": bool(apply_modifiers),
        "export_texcoords": True,
        "export_normals": True,
        "export_tangents": bool(export_tangents),
        "export_materials": "EXPORT",
        "export_cameras": bool(export_cameras),
        "export_lights": bool(export_lights),
        "export_animations": bool(export_animations),
        "export_skins": bool(export_animations),
    }


def validate_material_pbr_links(
    *,
    material_name: str,
    has_principled: bool,
    has_base_color_tex: bool,
    has_normal_tex: bool,
    has_normal_map_node: bool,
    has_roughness_tex: bool,
    has_metallic_tex: bool,
    has_ao_output: bool,
) -> list[str]:
    """Return human-readable warnings for a Blender material before glTF/Stratum export."""
    warnings: list[str] = []
    if not has_principled:
        warnings.append(
            f"[{material_name}] Missing Principled BSDF node; glTF 2.0 exporter requires Principled BSDF for PBR."
        )
        return warnings
    if has_normal_tex and not has_normal_map_node:
        warnings.append(
            f"[{material_name}] Image texture connected to Normal without a Normal Map node."
        )
    if (has_roughness_tex or has_metallic_tex) and not has_ao_output:
        warnings.append(
            f"[{material_name}] Metallic/Roughness wired without glTF AO node (Stratum ORM packer defaults AO=1.0)."
        )
    if not has_base_color_tex and not has_roughness_tex and not has_metallic_tex:
        warnings.append(
            f"[{material_name}] Pure scalar PBR factors only (valid; no textures will be packed)."
        )
    return warnings


def run_stratum_import(
    cmd: list[str],
    timeout_sec: float = 120.0,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Execute `stratum import` and parse optional `--json` output."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError:
        return False, f"Stratum CLI executable not found: {cmd[0]}", None
    except subprocess.TimeoutExpired:
        return False, f"Stratum import timed out after {timeout_sec:.0f}s", None
    except OSError as exc:
        return False, f"Failed launching Stratum CLI: {exc}", None

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    payload: dict[str, Any] | None = None
    if stdout.startswith("{"):
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = None

    if proc.returncode != 0:
        if payload and isinstance(payload.get("error"), dict):
            msg = str(payload["error"].get("message", "Unknown import error"))
        else:
            msg = stderr or stdout or f"stratum import exited with code {proc.returncode}"
        return False, msg, payload

    if payload and payload.get("ok") is True:
        summary = (
            f"Imported {payload.get('asset_name', 'asset')} -> {payload.get('output_path', '')} "
            f"(entities={payload.get('entity_count', 0)}, meshes={payload.get('mesh_count', 0)}, "
            f"textures={payload.get('texture_count', 0)}, skins={payload.get('skin_count', 0)})"
        )
        return True, summary, payload

    return True, stdout or "Stratum import succeeded.", payload


# ---------------------------------------------------------------------------
# Blender Addon Implementation (active when `bpy` is available)
# ---------------------------------------------------------------------------

if HAS_BPY:

    def _default_asset_name(context: Any, props: Any) -> str:
        if props.asset_name.strip():
            return sanitize_asset_name(props.asset_name)
        if props.export_selected_only and context.active_object is not None:
            return sanitize_asset_name(context.active_object.name)
        blend_path = bpy.data.filepath
        if blend_path:
            return sanitize_asset_name(Path(blend_path).stem)
        return sanitize_asset_name(context.scene.name, "BlenderScene")

    def _resolve_project_dir(props: Any) -> Path | None:
        raw = bpy.path.abspath(props.project_dir).strip() if props.project_dir else ""
        if not raw:
            if bpy.data.filepath:
                return Path(bpy.data.filepath).parent / "stratum_export"
            return None
        return Path(raw)

    def _export_glb_file(context: Any, props: Any, glb_path: Path) -> tuple[bool, str]:
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        kwargs = build_gltf_export_kwargs(
            glb_path,
            export_selected=props.export_selected_only,
            y_up=props.export_yup,
            apply_modifiers=props.apply_modifiers,
            export_cameras=props.export_cameras,
            export_lights=props.export_lights,
            export_animations=props.export_animations,
            export_tangents=props.export_tangents,
        )
        # Filter kwargs against current Blender glTF exporter RNA properties for 4.x / 5.x portability
        op_rna = bpy.ops.export_scene.gltf.get_rna_type()
        valid_keys = {p.identifier for p in op_rna.properties}
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}

        try:
            res = bpy.ops.export_scene.gltf(**filtered)
        except Exception as exc:
            return False, f"Blender glTF export raised error: {exc}"

        if "FINISHED" not in res:
            return False, f"Blender glTF export did not finish (result={res})"
        return True, f"Exported GLB to {glb_path}"

    def _export_and_import_pipeline(context: Any, props: Any) -> tuple[bool, str]:
        out_dir = _resolve_project_dir(props)
        if out_dir is None:
            return False, "Set Stratum Project Dir (or save the .blend file first)."

        asset_name = _default_asset_name(context, props)
        export_dir = out_dir / ".stratum_blender_staging"
        export_dir.mkdir(parents=True, exist_ok=True)
        glb_path = export_dir / f"{asset_name}.glb"

        ok, msg = _export_glb_file(context, props, glb_path)
        if not ok:
            props.last_status = msg
            return False, msg

        cli_bin = resolve_stratum_cli(props.stratum_cli_path)
        cmd = build_stratum_import_command(
            stratum_cli=cli_bin,
            glb_path=glb_path,
            out_dir=out_dir,
            target=props.import_as,
            asset_name=asset_name,
            compression=props.compression,
            max_size=props.max_texture_size,
            json_output=True,
        )
        imp_ok, imp_msg, payload = run_stratum_import(cmd)
        props.last_status = imp_msg
        if imp_ok and payload and isinstance(payload.get("output_path"), str):
            props.last_output_path = payload["output_path"]
        return imp_ok, imp_msg

    def _inspect_blender_material(mat: Any) -> list[str]:
        if not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            return validate_material_pbr_links(
                material_name=mat.name,
                has_principled=False,
                has_base_color_tex=False,
                has_normal_tex=False,
                has_normal_map_node=False,
                has_roughness_tex=False,
                has_metallic_tex=False,
                has_ao_output=False,
            )

        nodes = mat.node_tree.nodes
        principled = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        has_ao = any(
            n.type == "GROUP"
            and n.node_tree is not None
            and "gltf" in n.node_tree.name.lower()
            for n in nodes
        )
        if principled is None:
            return validate_material_pbr_links(
                material_name=mat.name,
                has_principled=False,
                has_base_color_tex=False,
                has_normal_tex=False,
                has_normal_map_node=False,
                has_roughness_tex=False,
                has_metallic_tex=False,
                has_ao_output=has_ao,
            )

        def _is_linked(sock_name: str) -> bool:
            sock = principled.inputs.get(sock_name)
            return sock is not None and sock.is_linked

        has_normal_link = _is_linked("Normal")
        has_normal_map_node = False
        if has_normal_link:
            n_sock = principled.inputs["Normal"]
            has_normal_map_node = any(
                lnk.from_node.type == "NORMAL_MAP" for lnk in n_sock.links
            )

        return validate_material_pbr_links(
            material_name=mat.name,
            has_principled=True,
            has_base_color_tex=_is_linked("Base Color"),
            has_normal_tex=has_normal_link,
            has_normal_map_node=has_normal_map_node,
            has_roughness_tex=_is_linked("Roughness"),
            has_metallic_tex=_is_linked("Metallic"),
            has_ao_output=has_ao,
        )

    class StratumBridgeProperties(PropertyGroup):
        stratum_cli_path: StringProperty(  # type: ignore[valid-type]
            name="Stratum CLI",
            description="Path to the `stratum` executable (or 'stratum' if on PATH)",
            default="stratum",
            subtype="FILE_PATH",
        )
        project_dir: StringProperty(  # type: ignore[valid-type]
            name="Project Dir",
            description="Target Stratum project/output directory for imported assets and .stprefab/.stscene",
            default="",
            subtype="DIR_PATH",
        )
        asset_name: StringProperty(  # type: ignore[valid-type]
            name="Asset Name",
            description="Optional asset name override (defaults to active object or .blend filename)",
            default="",
        )
        import_as: EnumProperty(  # type: ignore[valid-type]
            name="Import As",
            description="Generate a reusable .stprefab or a standalone .stscene",
            items=[
                ("prefab", "Prefab (.stprefab)", "Reusable prefab ready for scene instancing and overrides"),
                ("scene", "Scene (.stscene)", "Standalone schema v2 scene including cameras and lights"),
            ],
            default="prefab",
        )
        compression: EnumProperty(  # type: ignore[valid-type]
            name="Compression",
            description="GPU block compression applied to emitted .sttex textures",
            items=[
                ("none", "None (RGBA8)", "Uncompressed RGBA8 .sttex textures"),
                ("bc1", "BC1 (Opaque RGB)", "BC1 color/ORM + BC5 normal maps"),
                ("bc3", "BC3 (RGBA)", "BC3 color/ORM + BC5 normal maps"),
                ("bc5", "BC5 (Normal Focus)", "BC5 normal maps + BC3 color/ORM"),
            ],
            default="none",
        )
        max_texture_size: IntProperty(  # type: ignore[valid-type]
            name="Max Texture Size",
            description="Optional maximum texture dimension (0 = keep original resolution)",
            default=0,
            min=0,
            max=16384,
        )
        export_selected_only: BoolProperty(  # type: ignore[valid-type]
            name="Selected Objects Only",
            description="Export only currently selected objects",
            default=False,
        )
        export_yup: BoolProperty(  # type: ignore[valid-type]
            name="Convert +Y Up",
            description="Convert Blender Z-up coordinates to Stratum/glTF right-handed +Y up",
            default=True,
        )
        export_scale: FloatProperty(  # type: ignore[valid-type]
            name="Unit Scale",
            description="Reference scale reminder (Stratum uses 1 unit = 1 meter)",
            default=1.0,
            min=0.001,
            max=1000.0,
        )
        apply_modifiers: BoolProperty(  # type: ignore[valid-type]
            name="Apply Modifiers",
            description="Bake viewport modifiers on exported meshes",
            default=True,
        )
        export_cameras: BoolProperty(  # type: ignore[valid-type]
            name="Export Cameras",
            description="Include perspective cameras in the GLB",
            default=True,
        )
        export_lights: BoolProperty(  # type: ignore[valid-type]
            name="Export Punctual Lights",
            description="Include KHR_lights_punctual directional/point/spot lights",
            default=True,
        )
        export_animations: BoolProperty(  # type: ignore[valid-type]
            name="Export Skins & Animations",
            description="Include armatures, skin weights, and animation actions",
            default=True,
        )
        export_tangents: BoolProperty(  # type: ignore[valid-type]
            name="Export Tangents",
            description="Export MikkTSpace tangents (Stratum also generates orthonormal tangents if omitted)",
            default=True,
        )
        live_sync_on_save: BoolProperty(  # type: ignore[valid-type]
            name="Live Sync on Save",
            description="Automatically export GLB and reimport into Stratum every time this .blend is saved",
            default=False,
        )
        last_status: StringProperty(  # type: ignore[valid-type]
            name="Last Status",
            default="Ready",
        )
        last_output_path: StringProperty(  # type: ignore[valid-type]
            name="Last Output",
            default="",
        )

    class STRATUM_OT_export_glb(Operator):
        bl_idname = "stratum.export_glb"
        bl_label = "Export GLB Only"
        bl_description = "Export current Blender scene or selection to a binary .glb file"

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            out_dir = _resolve_project_dir(props)
            if out_dir is None:
                self.report({"ERROR"}, "Set Project Dir or save the .blend file first.")
                return {"CANCELLED"}
            asset_name = _default_asset_name(context, props)
            glb_path = out_dir / "source_exports" / f"{asset_name}.glb"
            ok, msg = _export_glb_file(context, props, glb_path)
            props.last_status = msg
            self.report({"INFO"} if ok else {"ERROR"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    class STRATUM_OT_export_and_import(Operator):
        bl_idname = "stratum.export_and_import"
        bl_label = "Export & Import to Stratum"
        bl_description = (
            "Export GLB and run `stratum import` to cook .stmesh/.sttex (ORM packed), "
            "preserve .stmeta UUIDs & EntityIds, and hot-reload Stratum EditorApp"
        )

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            ok, msg = _export_and_import_pipeline(context, props)
            self.report({"INFO"} if ok else {"ERROR"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    class STRATUM_OT_toggle_live_sync(Operator):
        bl_idname = "stratum.toggle_live_sync"
        bl_label = "Toggle Live Sync on Save"
        bl_description = "Enable or disable automatic Stratum reimport on every .blend save"

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            props.live_sync_on_save = not props.live_sync_on_save
            state = "ENABLED" if props.live_sync_on_save else "DISABLED"
            props.last_status = f"Live Sync {state}"
            self.report({"INFO"}, f"Stratum Live Sync {state}")
            return {"FINISHED"}

    class STRATUM_OT_check_materials(Operator):
        bl_idname = "stratum.check_materials"
        bl_label = "Check PBR / ORM Materials"
        bl_description = "Audit materials for Principled BSDF, Normal Map, and ORM packing readiness"

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            objects = (
                list(context.selected_objects)
                if props.export_selected_only
                else list(context.scene.objects)
            )
            seen_mats: set[str] = set()
            all_warnings: list[str] = []
            for obj in objects:
                for slot in getattr(obj, "material_slots", []):
                    mat = slot.material
                    if mat is None or mat.name in seen_mats:
                        continue
                    seen_mats.add(mat.name)
                    all_warnings.extend(_inspect_blender_material(mat))

            if not seen_mats:
                msg = "No materials found on target objects."
                props.last_status = msg
                self.report({"INFO"}, msg)
                return {"FINISHED"}

            if not all_warnings:
                msg = f"All {len(seen_mats)} material(s) passed PBR/ORM readiness check."
                props.last_status = msg
                self.report({"INFO"}, msg)
            else:
                for w in all_warnings[:8]:
                    self.report({"WARNING"}, w)
                msg = f"Checked {len(seen_mats)} material(s): {len(all_warnings)} note(s)."
                props.last_status = msg
            return {"FINISHED"}

    class VIEW3D_PT_stratum_bridge(Panel):
        bl_label = "Stratum Bridge"
        bl_idname = "VIEW3D_PT_stratum_bridge"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Stratum"

        def draw(self, context: Any) -> None:
            layout = self.layout
            props = context.scene.stratum_bridge

            col = layout.column(align=True)
            col.prop(props, "stratum_cli_path")
            col.prop(props, "project_dir")
            col.prop(props, "asset_name")

            box = layout.box()
            box.label(text="Import Settings")
            box.prop(props, "import_as")
            box.prop(props, "compression")
            box.prop(props, "max_texture_size")

            exp_box = layout.box()
            exp_box.label(text="GLB Export Preset")
            exp_box.prop(props, "export_selected_only")
            exp_box.prop(props, "export_yup")
            exp_box.prop(props, "apply_modifiers")
            exp_box.prop(props, "export_tangents")
            exp_box.prop(props, "export_cameras")
            exp_box.prop(props, "export_lights")
            exp_box.prop(props, "export_animations")

            act = layout.column(align=True)
            act.scale_y = 1.3
            act.operator("stratum.export_and_import", icon="EXPORT")
            act.operator("stratum.export_glb", icon="FILE_3D")
            act.operator("stratum.check_materials", icon="MATERIAL")

            sync_box = layout.box()
            sync_box.prop(props, "live_sync_on_save")
            sync_box.operator(
                "stratum.toggle_live_sync",
                text="Disable Live Sync" if props.live_sync_on_save else "Enable Live Sync",
                icon="FILE_REFRESH",
            )

            status_box = layout.box()
            status_box.label(text=f"Status: {props.last_status}")
            if props.last_output_path:
                status_box.label(text=f"Output: {Path(props.last_output_path).name}")

    @persistent
    def _stratum_save_post_handler(_dummy: Any) -> None:
        context = bpy.context
        if context is None or getattr(context, "scene", None) is None:
            return
        props = getattr(context.scene, "stratum_bridge", None)
        if props is None or not props.live_sync_on_save:
            return
        ok, msg = _export_and_import_pipeline(context, props)
        prefix = "[Stratum Live Sync]"
        print(f"{prefix} {'OK' if ok else 'ERROR'}: {msg}")

    _CLASSES = (
        StratumBridgeProperties,
        STRATUM_OT_export_glb,
        STRATUM_OT_export_and_import,
        STRATUM_OT_toggle_live_sync,
        STRATUM_OT_check_materials,
        VIEW3D_PT_stratum_bridge,
    )

    def register() -> None:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.stratum_bridge = PointerProperty(type=StratumBridgeProperties)
        if _stratum_save_post_handler not in bpy.app.handlers.save_post:
            bpy.app.handlers.save_post.append(_stratum_save_post_handler)

    def unregister() -> None:
        if _stratum_save_post_handler in bpy.app.handlers.save_post:
            bpy.app.handlers.save_post.remove(_stratum_save_post_handler)
        if hasattr(bpy.types.Scene, "stratum_bridge"):
            del bpy.types.Scene.stratum_bridge
        for cls in reversed(_CLASSES):
            bpy.utils.unregister_class(cls)


def _run_self_test() -> int:
    """Verify pure-Python addon helpers outside Blender."""
    assert sanitize_asset_name("Hero Prop (v2)!") == "Hero_Prop_v2"
    assert sanitize_asset_name("   ") == "BlenderAsset"

    cmd = build_stratum_import_command(
        stratum_cli="/usr/local/bin/stratum",
        glb_path="/tmp/prop.glb",
        out_dir="/tmp/proj",
        target="prefab",
        asset_name="SciFi Crate",
        compression="bc3",
        max_size=2048,
        json_output=True,
    )
    assert cmd == [
        "/usr/local/bin/stratum",
        "import",
        "/tmp/prop.glb",
        "--out",
        "/tmp/proj",
        "--as",
        "prefab",
        "--compress",
        "bc3",
        "--name",
        "SciFi_Crate",
        "--max-size",
        "2048",
        "--json",
    ], f"Unexpected command: {cmd}"

    kwargs = build_gltf_export_kwargs("/tmp/scene.glb", export_selected=True, y_up=True)
    assert kwargs["export_format"] == "GLB"
    assert kwargs["export_yup"] is True
    assert kwargs["use_selection"] is True
    assert kwargs["export_lights"] is True

    warns = validate_material_pbr_links(
        material_name="MetalPanel",
        has_principled=True,
        has_base_color_tex=True,
        has_normal_tex=True,
        has_normal_map_node=False,
        has_roughness_tex=True,
        has_metallic_tex=True,
        has_ao_output=False,
    )
    assert len(warns) == 2, f"Expected 2 warnings, got {warns}"

    # Verify missing binary error path returns clean failure without raising
    with tempfile.TemporaryDirectory() as tmpdir:
        ok, msg, payload = run_stratum_import([os.path.join(tmpdir, "nonexistent_stratum_cli")])
        assert not ok and "not found" in msg.lower() and payload is None

    print("stratum_bridge.py self-test PASSED")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_run_self_test())
    if HAS_BPY:
        register()
