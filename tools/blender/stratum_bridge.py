# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Stratum Engine Contributors
"""
Stratum Engine Bridge — Blender 4.x / 5.x Addon (v2.0 Round-Trip Edition)

Provides bidirectional Blender <-> Stratum Engine glTF 2.0 / GLB workflow directly
from Blender's 3D Viewport N-panel ("Stratum"):
- Export Blender scenes/selections to GLB (`export_extras=True`, `export_morph=True`)
  and run `stratum import --preserve-overrides --diff-json` while preserving
  `.stmeta` UUIDs, persistent `EntityId`s, and Stratum-authored overrides.
- Import Stratum-exported `.glb` files (`STRATUM_OT_import_from_stratum`) and stamp
  `stratum_entity_id`, `stratum_material_graph`, `stratum_anim_graph`, and
  `stratum_prefab_uri` custom properties onto imported Blender objects.
- Pre-export validation checking scale, UVs, `UBX_`/`USP_`/`UCP_`/`UCX_` collider
  naming conventions, and PBR/ORM material node links.
- Content-hash skip cache to avoid redundant reimports when geometry/materials are
  unchanged.
- Non-blocking timer-polled subprocess Live Sync on `.blend` save (never freezes UI).

Zero external Python dependencies: uses only the Python standard library and `bpy`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

bl_info = {
    "name": "Stratum Engine Bridge",
    "author": "Stratum Engine Contributors",
    "version": (2, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Stratum",
    "description": (
        "Bidirectional Stratum <-> Blender GLB round-trip with extras.stratum "
        "identity preservation, collider validation, hash-skip, and non-blocking Live Sync."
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
# Pure-Python helpers (100% testable both inside Blender and standalone)
# ---------------------------------------------------------------------------

VALID_TARGETS = ("prefab", "scene")
VALID_COMPRESSIONS = ("none", "bc1", "bc3", "bc5")
COLLIDER_PREFIXES = ("UBX_", "USP_", "UCP_", "UCX_")
GLB_MAGIC = 0x46546C67  # "glTF"
GLB_CHUNK_JSON = 0x4E4F534A  # "JSON"
GLB_CHUNK_BIN = 0x004E4942  # "BIN\0"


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
    preserve_overrides: bool = True,
    diff_json: bool = False,
    dry_run: bool = False,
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
    if preserve_overrides:
        cmd.append("--preserve-overrides")
    if dry_run:
        cmd.append("--dry-run")
    if diff_json:
        cmd.append("--diff-json")
    elif json_output:
        cmd.append("--json")
    return cmd


def build_stratum_export_command(
    stratum_cli: str,
    scene_path: str | Path,
    out_glb_path: str | Path,
    *,
    entities: list[str] | None = None,
    include_colliders: bool = True,
    json_output: bool = True,
) -> list[str]:
    """Construct the exact argv list for `stratum export`."""
    cmd = [
        str(stratum_cli),
        "export",
        str(scene_path),
        "--out",
        str(out_glb_path),
    ]
    if entities:
        cleaned = [e.strip() for e in entities if e.strip()]
        if cleaned:
            cmd.extend(["--entities", ",".join(cleaned)])
    if not include_colliders:
        cmd.append("--no-colliders")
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
    export_extras: bool = True,
    export_morph: bool = True,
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
        "export_extras": bool(export_extras),
        "export_morph": bool(export_morph),
        "export_morph_normal": bool(export_morph),
    }


def parse_collider_proxy_candidates(name: str) -> tuple[str | None, str, str]:
    """
    Parse UBX_/USP_/UCP_/UCX_ collider proxy prefix, returning (kind, raw_target, stripped_target).
    `raw_target` preserves numeric suffixes on entity names (e.g., UBX_Pillar_01 -> 'Pillar_01'),
    while `stripped_target` strips trailing Blender/Unreal index suffixes ('Pillar').
    """
    for prefix in COLLIDER_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            raw = name[len(prefix) :]
            stripped = re.sub(r"\.\d+$", "", raw)
            stripped = re.sub(r"_\d+$", "", stripped)
            return prefix[:-1], raw, stripped
    return None, "", ""


def parse_collider_proxy_name(name: str) -> tuple[str | None, str]:
    """Parse UBX_/USP_/UCP_/UCX_ collider proxy prefix and stripped target entity name."""
    kind, _raw, stripped = parse_collider_proxy_candidates(name)
    return kind, stripped


def read_glb_stratum_extras(glb_path: str | Path) -> dict[str, Any]:
    """
    Pure-Python GLB 2.0 JSON chunk parser extracting scene/node/material `extras.stratum`
    metadata and collider proxy inventory without requiring Blender or external deps.
    """
    data = Path(glb_path).read_bytes()
    if len(data) < 20:
        raise ValueError("GLB file truncated (< 20 bytes)")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic: 0x{magic:08x}")
    if version != 2:
        raise ValueError(f"Unsupported GLB version: {version}")
    if total_len < 20 or total_len > len(data):
        raise ValueError("GLB declared length exceeds file size")

    cursor = 12
    json_payload: bytes | None = None
    while cursor + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, cursor)
        cursor += 8
        if chunk_len > total_len - cursor:
            raise ValueError("GLB chunk exceeds container bounds")
        if chunk_type == GLB_CHUNK_JSON and json_payload is None:
            json_payload = data[cursor : cursor + chunk_len]
            break
        cursor += chunk_len

    if not json_payload:
        raise ValueError("GLB missing JSON chunk")

    doc = json.loads(json_payload.decode("utf-8").rstrip("\x00 "))
    if not isinstance(doc, dict):
        raise ValueError("GLB JSON root is not an object")

    def _extract_stratum(extras: Any) -> dict[str, Any]:
        if not isinstance(extras, dict):
            return {}
        out: dict[str, Any] = {}
        # Flat Blender custom property fallbacks
        key_map = {
            "stratum_entity_id": "entity_id",
            "stratum_material_graph": "material_graph_uri",
            "stratum_material_graph_uri": "material_graph_uri",
            "stratum_anim_graph": "anim_graph_uri",
            "stratum_anim_graph_uri": "anim_graph_uri",
            "stratum_prefab_uri": "prefab_uri",
            "stratum_scene_revision": "scene_revision",
        }
        for flat_k, norm_k in key_map.items():
            if isinstance(extras.get(flat_k), str) and extras[flat_k]:
                out[norm_k] = extras[flat_k]
        # Structured extras.stratum overrides flat keys
        nested = extras.get("stratum")
        if isinstance(nested, dict):
            for k, v in nested.items():
                out[k] = v
        return out

    scene_extras: dict[str, Any] = {}
    scenes = doc.get("scenes")
    if isinstance(scenes, list) and scenes:
        sc_idx = doc.get("scene", 0)
        if not isinstance(sc_idx, int) or sc_idx < 0 or sc_idx >= len(scenes):
            sc_idx = 0
        if isinstance(scenes[sc_idx], dict):
            scene_extras = _extract_stratum(scenes[sc_idx].get("extras"))

    node_extras: dict[str, dict[str, Any]] = {}
    colliders: list[dict[str, str]] = []
    nodes = doc.get("nodes")
    if isinstance(nodes, list):
        for idx, n in enumerate(nodes):
            if not isinstance(n, dict):
                continue
            nname = n.get("name") or f"Node_{idx}"
            ckind, ctarget = parse_collider_proxy_name(nname)
            if ckind is not None:
                colliders.append({"node": nname, "kind": ckind, "target": ctarget})
            st = _extract_stratum(n.get("extras"))
            if st:
                node_extras[nname] = st

    material_extras: dict[str, dict[str, Any]] = {}
    materials = doc.get("materials")
    if isinstance(materials, list):
        for idx, m in enumerate(materials):
            if not isinstance(m, dict):
                continue
            mname = m.get("name") or f"Material_{idx}"
            st = _extract_stratum(m.get("extras"))
            if st:
                material_extras[mname] = st

    return {
        "scene": scene_extras,
        "nodes": node_extras,
        "materials": material_extras,
        "colliders": colliders,
    }


def stamp_stratum_custom_properties(target_obj: Any, stratum_meta: dict[str, Any]) -> int:
    """
    Stamp Stratum round-trip custom properties onto a Blender Object (or dict in tests).
    Returns number of properties stamped.
    """
    mapping = (
        ("entity_id", "stratum_entity_id"),
        ("material_graph_uri", "stratum_material_graph"),
        ("anim_graph_uri", "stratum_anim_graph"),
        ("prefab_uri", "stratum_prefab_uri"),
        ("scene_revision", "stratum_scene_revision"),
    )
    count = 0
    for src_key, prop_key in mapping:
        val = stratum_meta.get(src_key)
        if isinstance(val, str) and val:
            target_obj[prop_key] = val
            count += 1
    return count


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


@dataclasses.dataclass
class SceneObjectSpec:
    """Lightweight pure-Python descriptor for pre-export validation."""

    name: str
    obj_type: str = "MESH"  # MESH | EMPTY | CAMERA | LIGHT | ARMATURE
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    has_uv_layer: bool = True
    vertex_count: int = 8
    parent_name: str = ""
    material_names: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ValidationReport:
    errors: list[str] = dataclasses.field(default_factory=list)
    warnings: list[str] = dataclasses.field(default_factory=list)
    mesh_count: int = 0
    collider_count: int = 0

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def validate_export_scene(
    objects: list[SceneObjectSpec],
    material_warnings: dict[str, list[str]] | None = None,
) -> ValidationReport:
    """
    Validate objects & materials before exporting GLB to Stratum:
    - Scale checks (zero/negative scale = error; unapplied non-unit scale = warning)
    - UV checks (missing UV layer on renderable mesh = warning)
    - Collider naming checks (UBX_/USP_/UCP_/UCX_ target existence & geometry, typo detection)
    - PBR / ORM material warnings
    """
    report = ValidationReport()
    render_names = {
        o.name
        for o in objects
        if parse_collider_proxy_name(o.name)[0] is None
    }
    render_names_lower = {n.lower() for n in render_names}

    for obj in objects:
        sx, sy, sz = obj.scale
        if sx <= 1e-6 or sy <= 1e-6 or sz <= 1e-6:
            report.errors.append(
                f"[{obj.name}] Zero or negative scale ({sx:.3f}, {sy:.3f}, {sz:.3f}) causes inverted/degenerate bounds."
            )

        # Detect malformed collider prefix typos (e.g., UBXCube without underscore or lowercase ubx_)
        if re.match(r"^(ubx|usp|ucp|ucx)_", obj.name) and not obj.name.startswith(COLLIDER_PREFIXES):
            report.errors.append(
                f"[{obj.name}] Collider prefix must be uppercase (UBX_/USP_/UCP_/UCX_)."
            )
            continue
        if re.match(r"^(UBX|USP|UCP|UCX)[^_]", obj.name):
            report.warnings.append(
                f"[{obj.name}] Looks like a collider prefix missing '_' separator (expected UBX_/USP_/UCP_/UCX_)."
            )

        ckind, ctarget_raw, ctarget_base = parse_collider_proxy_candidates(obj.name)
        if ckind is not None:
            report.collider_count += 1
            if obj.obj_type == "MESH" and obj.vertex_count <= 0:
                report.errors.append(f"[{obj.name}] Collider proxy mesh has zero vertices.")
            if (
                not obj.parent_name
                and ctarget_raw.lower() not in render_names_lower
                and ctarget_base.lower() not in render_names_lower
            ):
                report.warnings.append(
                    f"[{obj.name}] Top-level {ckind}_ collider has no parent and no matching target mesh '{ctarget_raw}'."
                )
            continue

        if obj.obj_type == "MESH":
            report.mesh_count += 1
            if obj.vertex_count <= 0:
                report.warnings.append(f"[{obj.name}] Mesh object has zero vertices.")
            if not obj.has_uv_layer:
                report.warnings.append(
                    f"[{obj.name}] Renderable mesh has no UV map (textures/normal maps require TEXCOORD_0)."
                )
            if (
                abs(sx - 1.0) > 1e-3
                or abs(sy - 1.0) > 1e-3
                or abs(sz - 1.0) > 1e-3
            ):
                if abs(sx - sy) > 1e-3 or abs(sy - sz) > 1e-3:
                    report.warnings.append(
                        f"[{obj.name}] Non-uniform unapplied scale ({sx:.3f}, {sy:.3f}, {sz:.3f}); consider Ctrl+A Apply Scale."
                    )

    if material_warnings:
        for _mname, warns in sorted(material_warnings.items()):
            report.warnings.extend(warns)

    return report


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file for hash-skip detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ExportHashCache:
    """Tracks last successfully imported GLB SHA-256 keyed by import configuration."""

    def __init__(self) -> None:
        self._hashes: dict[str, str] = {}

    def make_key(
        self,
        out_dir: str | Path,
        target: str,
        asset_name: str,
        compression: str,
        max_size: int,
        preserve_overrides: bool,
    ) -> str:
        return f"{Path(out_dir).resolve()}|{target}|{asset_name}|{compression}|{max_size}|{int(preserve_overrides)}"

    def should_skip(self, key: str, glb_sha256: str) -> bool:
        return bool(glb_sha256) and self._hashes.get(key) == glb_sha256

    def record_success(self, key: str, glb_sha256: str) -> None:
        if glb_sha256:
            self._hashes[key] = glb_sha256

    def clear(self) -> None:
        self._hashes.clear()


def parse_stratum_import_output(
    returncode: int,
    stdout: str,
    stderr: str,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Parse stdout/stderr from `stratum import [--json|--diff-json]` into (ok, summary, payload)."""
    out_s = stdout.strip()
    err_s = stderr.strip()
    payload: dict[str, Any] | None = None
    if out_s.startswith("{"):
        try:
            payload = json.loads(out_s)
        except json.JSONDecodeError:
            payload = None

    if returncode != 0:
        if payload and isinstance(payload.get("error"), dict):
            msg = str(payload["error"].get("message", "Unknown import error"))
        else:
            msg = err_s or out_s or f"stratum import exited with code {returncode}"
        return False, msg, payload

    if payload and payload.get("ok") is True:
        diff_note = ""
        diff = payload.get("diff")
        if isinstance(diff, dict):
            added = len(diff.get("added_entities", []))
            upd = len(diff.get("updated_entities", []))
            rem = len(diff.get("removed_entities", []))
            kept = int(diff.get("preserved_override_count", 0))
            diff_note = f", diff=+{added}/~{upd}/-{rem} kept={kept}"
        summary = (
            f"Imported {payload.get('asset_name', 'asset')} -> {payload.get('output_path', '')} "
            f"(entities={payload.get('entity_count', 0)}, meshes={payload.get('mesh_count', 0)}, "
            f"textures={payload.get('texture_count', 0)}, colliders={payload.get('collider_count', 0)}, "
            f"skins={payload.get('skin_count', 0)}{diff_note})"
        )
        return True, summary, payload

    return True, out_s or "Stratum import succeeded.", payload


def run_stratum_import(
    cmd: list[str],
    timeout_sec: float = 120.0,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Execute `stratum import` synchronously and parse optional `--json`/`--diff-json` output."""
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

    return parse_stratum_import_output(proc.returncode, proc.stdout, proc.stderr)


class AsyncStratumImportJob:
    """
    Non-blocking subprocess wrapper polled by `bpy.app.timers` so Live Sync on save
    never freezes Blender's UI thread. Redirects stdout/stderr to auto-unlinked
    TemporaryFiles to prevent OS pipe-buffer deadlocks on large `--diff-json` outputs
    and guarantees FD + process cleanup on both completion and cancellation.
    """

    def __init__(
        self,
        cmd: list[str],
        *,
        timeout_sec: float = 120.0,
        cache_key: str = "",
        glb_sha256: str = "",
    ) -> None:
        self.cmd = list(cmd)
        self.timeout_sec = float(timeout_sec)
        self.cache_key = cache_key
        self.glb_sha256 = glb_sha256
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_file: Any = None
        self._stderr_file: Any = None
        self._started_at: float = 0.0
        self.finished: bool = False
        self.ok: bool = False
        self.message: str = ""
        self.payload: dict[str, Any] | None = None

    def _close_io_files(self) -> None:
        for attr in ("_stdout_file", "_stderr_file"):
            fh = getattr(self, attr, None)
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def __del__(self) -> None:
        try:
            if not self.finished:
                self.cancel()
            else:
                self._close_io_files()
        except Exception:
            pass

    def start(self) -> bool:
        self._started_at = time.monotonic()
        try:
            self._stdout_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
            self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
            self._proc = subprocess.Popen(
                self.cmd,
                stdout=self._stdout_file,
                stderr=self._stderr_file,
                text=True,
            )
            return True
        except FileNotFoundError:
            self._close_io_files()
            self.finished = True
            self.ok = False
            self.message = f"Stratum CLI executable not found: {self.cmd[0]}"
            return False
        except OSError as exc:
            self._close_io_files()
            self.finished = True
            self.ok = False
            self.message = f"Failed launching Stratum CLI: {exc}"
            return False

    def poll(self) -> bool:
        """Returns True once the job has completed (or timed out), False while still running."""
        if self.finished:
            return True
        if self._proc is None:
            self._close_io_files()
            self.finished = True
            return True

        rc = self._proc.poll()
        if rc is None:
            if (time.monotonic() - self._started_at) > self.timeout_sec:
                self.cancel()
                self.ok = False
                self.message = f"Stratum Live Sync timed out after {self.timeout_sec:.0f}s"
                self.finished = True
                return True
            return False

        try:
            self._proc.wait(timeout=1.0)
        except Exception:
            pass

        stdout = ""
        stderr = ""
        try:
            if self._stdout_file is not None:
                self._stdout_file.flush()
                self._stdout_file.seek(0)
                stdout = self._stdout_file.read()
            if self._stderr_file is not None:
                self._stderr_file.flush()
                self._stderr_file.seek(0)
                stderr = self._stderr_file.read()
        finally:
            self._close_io_files()
            self._proc = None

        self.ok, self.message, self.payload = parse_stratum_import_output(rc, stdout, stderr)
        self.finished = True
        return True

    def cancel(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2.0)
                except Exception:
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=2.0)
                    except Exception:
                        pass
            else:
                try:
                    self._proc.wait(timeout=0.5)
                except Exception:
                    pass
            self._proc = None
        self._close_io_files()
        self.finished = True


_GLOBAL_HASH_CACHE = ExportHashCache()


# ---------------------------------------------------------------------------
# Blender Addon Implementation (active when `bpy` is available)
# ---------------------------------------------------------------------------

if HAS_BPY:
    _ACTIVE_SYNC_JOB: AsyncStratumImportJob | None = None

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

    def _validate_blender_scene(context: Any, props: Any) -> ValidationReport:
        objects = (
            list(context.selected_objects)
            if props.export_selected_only
            else list(context.scene.objects)
        )
        specs: list[SceneObjectSpec] = []
        mat_warns: dict[str, list[str]] = {}
        for obj in objects:
            has_uv = True
            vcount = 0
            if obj.type == "MESH" and obj.data is not None:
                has_uv = len(getattr(obj.data, "uv_layers", [])) > 0
                vcount = len(getattr(obj.data, "vertices", []))
            mnames: list[str] = []
            for slot in getattr(obj, "material_slots", []):
                mat = slot.material
                if mat is None:
                    continue
                mnames.append(mat.name)
                if mat.name not in mat_warns:
                    mat_warns[mat.name] = _inspect_blender_material(mat)
            specs.append(
                SceneObjectSpec(
                    name=obj.name,
                    obj_type=obj.type,
                    scale=(float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2])),
                    has_uv_layer=has_uv,
                    vertex_count=vcount,
                    parent_name=obj.parent.name if obj.parent is not None else "",
                    material_names=mnames,
                )
            )
        return validate_export_scene(specs, mat_warns)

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
            export_extras=True,
            export_morph=True,
        )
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

    def _prepare_import_invocation(
        context: Any,
        props: Any,
        *,
        force: bool = False,
    ) -> tuple[bool, bool, str, list[str], str, str]:
        """
        Export GLB, check SHA-256 hash-skip, and build `stratum import` command.
        Returns (ok, skipped, message, cmd, cache_key, glb_sha256).
        """
        out_dir = _resolve_project_dir(props)
        if out_dir is None:
            return False, False, "Set Stratum Project Dir (or save the .blend file first).", [], "", ""

        asset_name = _default_asset_name(context, props)
        export_dir = out_dir / ".stratum_blender_staging"
        export_dir.mkdir(parents=True, exist_ok=True)
        glb_path = export_dir / f"{asset_name}.glb"

        ok, msg = _export_glb_file(context, props, glb_path)
        if not ok:
            props.last_status = msg
            return False, False, msg, [], "", ""

        glb_sha = compute_file_sha256(glb_path)
        cache_key = _GLOBAL_HASH_CACHE.make_key(
            out_dir,
            props.import_as,
            asset_name,
            props.compression,
            props.max_texture_size,
            props.preserve_overrides,
        )
        if props.enable_hash_skip and not force and _GLOBAL_HASH_CACHE.should_skip(cache_key, glb_sha):
            skip_msg = f"Hash-skip: {asset_name}.glb unchanged ({glb_sha[:10]})"
            props.last_status = skip_msg
            return True, True, skip_msg, [], cache_key, glb_sha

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
            preserve_overrides=props.preserve_overrides,
            diff_json=True,
        )
        return True, False, "", cmd, cache_key, glb_sha

    def _export_and_import_pipeline(context: Any, props: Any, *, force: bool = False) -> tuple[bool, str]:
        ok, skipped, msg, cmd, cache_key, glb_sha = _prepare_import_invocation(context, props, force=force)
        if not ok:
            return False, msg
        if skipped:
            return True, msg

        imp_ok, imp_msg, payload = run_stratum_import(cmd)
        props.last_status = imp_msg
        if imp_ok:
            _GLOBAL_HASH_CACHE.record_success(cache_key, glb_sha)
            if payload and isinstance(payload.get("output_path"), str):
                props.last_output_path = payload["output_path"]
        return imp_ok, imp_msg

    def _poll_live_sync_timer() -> float | None:
        global _ACTIVE_SYNC_JOB
        job = _ACTIVE_SYNC_JOB
        if job is None:
            return None
        if not job.poll():
            return 0.1  # Re-poll in 100ms without blocking UI

        _ACTIVE_SYNC_JOB = None
        if job.ok and job.cache_key and job.glb_sha256:
            _GLOBAL_HASH_CACHE.record_success(job.cache_key, job.glb_sha256)

        context = bpy.context
        if context is not None and getattr(context, "scene", None) is not None:
            props = getattr(context.scene, "stratum_bridge", None)
            if props is not None:
                props.last_status = job.message
                if job.ok and job.payload and isinstance(job.payload.get("output_path"), str):
                    props.last_output_path = job.payload["output_path"]
        print(f"[Stratum Live Sync] {'OK' if job.ok else 'ERROR'}: {job.message}")
        return None  # Unregister timer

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
        import_glb_path: StringProperty(  # type: ignore[valid-type]
            name="Import GLB",
            description="Path to a .glb exported from Stratum to import into Blender with extras.stratum",
            default="",
            subtype="FILE_PATH",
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
        preserve_overrides: BoolProperty(  # type: ignore[valid-type]
            name="Preserve Stratum Overrides",
            description="3-way merge keeping Stratum-authored components, EntityIds, and graph bindings on reimport",
            default=True,
        )
        enable_hash_skip: BoolProperty(  # type: ignore[valid-type]
            name="Hash-Skip Unchanged GLB",
            description="Skip invoking `stratum import` when exported GLB SHA-256 matches the last successful sync",
            default=True,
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
            name="Live Sync on Save (Async)",
            description="Automatically export GLB and run non-blocking Stratum reimport on every .blend save",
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

    class STRATUM_OT_import_from_stratum(Operator):
        bl_idname = "stratum.import_from_stratum"
        bl_label = "Import GLB from Stratum"
        bl_description = (
            "Import a Stratum-exported .glb and stamp stratum_entity_id, "
            "stratum_material_graph, stratum_anim_graph, and stratum_prefab_uri custom properties"
        )

        filepath: StringProperty(subtype="FILE_PATH", default="")  # type: ignore[valid-type]

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            raw_path = self.filepath.strip() or props.import_glb_path.strip()
            if not raw_path:
                self.report({"ERROR"}, "Set Import GLB path first.")
                return {"CANCELLED"}
            glb_path = Path(bpy.path.abspath(raw_path))
            if not glb_path.is_file():
                self.report({"ERROR"}, f"GLB file not found: {glb_path}")
                return {"CANCELLED"}

            try:
                extras = read_glb_stratum_extras(glb_path)
            except Exception as exc:
                self.report({"ERROR"}, f"Failed reading GLB extras: {exc}")
                return {"CANCELLED"}

            before_objs = set(context.scene.objects)
            try:
                res = bpy.ops.import_scene.gltf(filepath=str(glb_path))
            except Exception as exc:
                self.report({"ERROR"}, f"Blender glTF import failed: {exc}")
                return {"CANCELLED"}
            if "FINISHED" not in res:
                self.report({"ERROR"}, f"Blender glTF import did not finish (result={res})")
                return {"CANCELLED"}

            stamped = 0
            scene_meta = extras.get("scene", {})
            if isinstance(scene_meta, dict) and scene_meta.get("scene_revision"):
                context.scene["stratum_scene_revision"] = str(scene_meta["scene_revision"])

            node_extras = extras.get("nodes", {})
            new_objs = [o for o in context.scene.objects if o not in before_objs]
            for obj in new_objs:
                meta = node_extras.get(obj.name)
                if meta is None:
                    base_nm = re.sub(r"\.\d+$", "", obj.name)
                    meta = node_extras.get(base_nm)
                if isinstance(meta, dict):
                    stamped += stamp_stratum_custom_properties(obj, meta)

            msg = (
                f"Imported {glb_path.name}: {len(new_objs)} object(s), "
                f"{stamped} Stratum custom prop(s) stamped, {len(extras.get('colliders', []))} collider(s)"
            )
            props.last_status = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}

    class STRATUM_OT_export_glb(Operator):
        bl_idname = "stratum.export_glb"
        bl_label = "Export GLB Only"
        bl_description = "Export current Blender scene or selection to a binary .glb file (with extras & morphs)"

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
            "Export GLB (extras+morphs) and run `stratum import --preserve-overrides --diff-json` "
            "preserving .stmeta UUIDs, EntityIds, and Stratum-authored overrides"
        )

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            ok, msg = _export_and_import_pipeline(context, props, force=False)
            self.report({"INFO"} if ok else {"ERROR"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    class STRATUM_OT_toggle_live_sync(Operator):
        bl_idname = "stratum.toggle_live_sync"
        bl_label = "Toggle Live Sync on Save"
        bl_description = "Enable or disable automatic non-blocking Stratum reimport on every .blend save"

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            props.live_sync_on_save = not props.live_sync_on_save
            state = "ENABLED" if props.live_sync_on_save else "DISABLED"
            props.last_status = f"Live Sync {state}"
            self.report({"INFO"}, f"Stratum Live Sync {state}")
            return {"FINISHED"}

    class STRATUM_OT_validate_scene(Operator):
        bl_idname = "stratum.validate_scene"
        bl_label = "Validate Scene (Scale/UV/Colliders/PBR)"
        bl_description = "Pre-export validation for scale, UVs, UBX_/USP_/UCP_/UCX_ colliders, and PBR/ORM materials"

        def execute(self, context: Any) -> set[str]:
            props = context.scene.stratum_bridge
            report = _validate_blender_scene(context, props)
            for err in report.errors[:8]:
                self.report({"ERROR"}, err)
            for warn in report.warnings[:8]:
                self.report({"WARNING"}, warn)
            if report.ok and not report.warnings:
                msg = f"Validation PASS: {report.mesh_count} mesh(es), {report.collider_count} collider(s)."
                props.last_status = msg
                self.report({"INFO"}, msg)
                return {"FINISHED"}
            msg = (
                f"Validation: {len(report.errors)} error(s), {len(report.warnings)} warning(s) "
                f"({report.mesh_count} meshes, {report.collider_count} colliders)"
            )
            props.last_status = msg
            return {"FINISHED"} if report.ok else {"CANCELLED"}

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

            imp_box = layout.box()
            imp_box.label(text="Import From Stratum")
            imp_box.prop(props, "import_glb_path")
            imp_box.operator("stratum.import_from_stratum", icon="IMPORT")

            box = layout.box()
            box.label(text="Stratum Import Settings")
            box.prop(props, "import_as")
            box.prop(props, "compression")
            box.prop(props, "max_texture_size")
            box.prop(props, "preserve_overrides")
            box.prop(props, "enable_hash_skip")

            exp_box = layout.box()
            exp_box.label(text="GLB Export Preset (Extras + Morphs ON)")
            exp_box.prop(props, "export_selected_only")
            exp_box.prop(props, "export_yup")
            exp_box.prop(props, "apply_modifiers")
            exp_box.prop(props, "export_tangents")
            exp_box.prop(props, "export_cameras")
            exp_box.prop(props, "export_lights")
            exp_box.prop(props, "export_animations")

            act = layout.column(align=True)
            act.scale_y = 1.25
            act.operator("stratum.export_and_import", icon="EXPORT")
            act.operator("stratum.export_glb", icon="FILE_3D")
            act.operator("stratum.validate_scene", icon="CHECKMARK")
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
        global _ACTIVE_SYNC_JOB
        context = bpy.context
        if context is None or getattr(context, "scene", None) is None:
            return
        props = getattr(context.scene, "stratum_bridge", None)
        if props is None or not props.live_sync_on_save:
            return

        ok, skipped, msg, cmd, cache_key, glb_sha = _prepare_import_invocation(context, props, force=False)
        if not ok or skipped:
            print(f"[Stratum Live Sync] {'SKIP' if skipped else 'ERROR'}: {msg}")
            return

        if _ACTIVE_SYNC_JOB is not None and not _ACTIVE_SYNC_JOB.finished:
            _ACTIVE_SYNC_JOB.cancel()

        job = AsyncStratumImportJob(cmd, timeout_sec=120.0, cache_key=cache_key, glb_sha256=glb_sha)
        if not job.start():
            props.last_status = job.message
            print(f"[Stratum Live Sync] ERROR: {job.message}")
            return

        _ACTIVE_SYNC_JOB = job
        props.last_status = "Live Sync running..."
        if not bpy.app.timers.is_registered(_poll_live_sync_timer):
            bpy.app.timers.register(_poll_live_sync_timer, first_interval=0.1)

    _CLASSES = (
        StratumBridgeProperties,
        STRATUM_OT_import_from_stratum,
        STRATUM_OT_export_glb,
        STRATUM_OT_export_and_import,
        STRATUM_OT_toggle_live_sync,
        STRATUM_OT_validate_scene,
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
        global _ACTIVE_SYNC_JOB
        if _ACTIVE_SYNC_JOB is not None:
            _ACTIVE_SYNC_JOB.cancel()
            _ACTIVE_SYNC_JOB = None
        if bpy.app.timers.is_registered(_poll_live_sync_timer):
            bpy.app.timers.unregister(_poll_live_sync_timer)
        if _stratum_save_post_handler in bpy.app.handlers.save_post:
            bpy.app.handlers.save_post.remove(_stratum_save_post_handler)
        if hasattr(bpy.types.Scene, "stratum_bridge"):
            del bpy.types.Scene.stratum_bridge
        for cls in reversed(_CLASSES):
            bpy.utils.unregister_class(cls)


# ---------------------------------------------------------------------------
# Comprehensive Standalone Self-Test (zero Blender GUI required)
# ---------------------------------------------------------------------------

def _build_synthetic_glb(json_obj: dict[str, Any], bin_payload: bytes = b"") -> bytes:
    """Build a valid 4-byte aligned binary GLB 2.0 container in pure Python."""
    jbytes = json.dumps(json_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "
    bbytes = bytes(bin_payload)
    while len(bbytes) % 4 != 0:
        bbytes += b"\x00"

    total_len = 12 + 8 + len(jbytes) + (8 + len(bbytes) if bbytes else 0)
    out = bytearray()
    out += struct.pack("<III", GLB_MAGIC, 2, total_len)
    out += struct.pack("<II", len(jbytes), GLB_CHUNK_JSON)
    out += jbytes
    if bbytes:
        out += struct.pack("<II", len(bbytes), GLB_CHUNK_BIN)
        out += bbytes
    return bytes(out)


def _run_self_test() -> int:
    """Thoroughly verify export/import/extras/colliders/validator/hash-skip/async sync."""
    # 1. Name sanitization & CLI command builders
    assert sanitize_asset_name("Hero Prop (v2)!") == "Hero_Prop_v2"
    assert sanitize_asset_name("   ") == "BlenderAsset"

    cmd = build_stratum_import_command(
        stratum_cli="/usr/local/bin/stratum",
        glb_path="/work/prop.glb",
        out_dir="/work/proj",
        target="scene",
        asset_name="SciFi Crate",
        compression="bc3",
        max_size=2048,
        json_output=True,
        preserve_overrides=True,
        diff_json=True,
    )
    assert cmd == [
        "/usr/local/bin/stratum",
        "import",
        "/work/prop.glb",
        "--out",
        "/work/proj",
        "--as",
        "scene",
        "--compress",
        "bc3",
        "--name",
        "SciFi_Crate",
        "--max-size",
        "2048",
        "--preserve-overrides",
        "--diff-json",
    ], f"Unexpected import command: {cmd}"

    exp_cmd = build_stratum_export_command(
        "/usr/local/bin/stratum",
        "/work/level.stscene",
        "/work/out.glb",
        entities=["Player", "CrateA"],
        include_colliders=False,
        json_output=True,
    )
    assert exp_cmd == [
        "/usr/local/bin/stratum",
        "export",
        "/work/level.stscene",
        "--out",
        "/work/out.glb",
        "--entities",
        "Player,CrateA",
        "--no-colliders",
        "--json",
    ], f"Unexpected export command: {exp_cmd}"

    # 2. glTF export kwargs MUST enable export_extras=True & export_morph=True
    kwargs = build_gltf_export_kwargs("/work/scene.glb", export_selected=True, y_up=True)
    assert kwargs["export_format"] == "GLB"
    assert kwargs["export_yup"] is True
    assert kwargs["use_selection"] is True
    assert kwargs["export_lights"] is True
    assert kwargs["export_extras"] is True
    assert kwargs["export_morph"] is True
    assert kwargs["export_morph_normal"] is True

    # 3. Collider proxy naming parser
    assert parse_collider_proxy_name("UBX_Crate") == ("UBX", "Crate")
    assert parse_collider_proxy_name("USP_Orb_01") == ("USP", "Orb")
    assert parse_collider_proxy_name("UCP_Pillar.002") == ("UCP", "Pillar")
    assert parse_collider_proxy_name("UCX_Hull_03") == ("UCX", "Hull")
    assert parse_collider_proxy_name("RegularMesh") == (None, "")

    # 4. Pure-Python GLB extras.stratum reader + custom property stamping + malformed GLB rejection
    with tempfile.TemporaryDirectory() as tmpdir:
        glb_file = Path(tmpdir) / "from_stratum.glb"
        glb_bytes = _build_synthetic_glb(
            {
                "asset": {"version": "2.0", "generator": "Stratum"},
                "scene": 0,
                "scenes": [
                    {
                        "name": "Citadel",
                        "nodes": [0, 2],
                        "extras": {"stratum": {"scene_revision": "rev-abc123", "export_scope": "full"}},
                    }
                ],
                "nodes": [
                    {
                        "name": "HeroRelic",
                        "children": [1],
                        "extras": {
                            "stratum": {
                                "entity_id": "11111111-2222-4333-8444-555555555555",
                                "material_graph_uri": "../materials/relic.stmat",
                                "anim_graph_uri": "../animations/relic.stanim",
                                "prefab_uri": "../prefabs/relic.stprefab",
                            }
                        },
                    },
                    {"name": "UBX_HeroRelic"},
                    {
                        "name": "FlatBlenderProp",
                        "extras": {
                            "stratum_entity_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
                            "stratum_material_graph": "../materials/flat.stmat",
                        },
                    },
                ],
                "materials": [
                    {
                        "name": "RelicMat",
                        "extras": {"stratum": {"material_graph_uri": "../materials/relic.stmat"}},
                    }
                ],
            }
        )
        glb_file.write_bytes(glb_bytes)

        parsed = read_glb_stratum_extras(glb_file)
        assert parsed["scene"]["scene_revision"] == "rev-abc123"
        assert parsed["nodes"]["HeroRelic"]["entity_id"] == "11111111-2222-4333-8444-555555555555"
        assert parsed["nodes"]["HeroRelic"]["material_graph_uri"] == "../materials/relic.stmat"
        assert parsed["nodes"]["HeroRelic"]["anim_graph_uri"] == "../animations/relic.stanim"
        assert parsed["nodes"]["HeroRelic"]["prefab_uri"] == "../prefabs/relic.stprefab"
        assert parsed["nodes"]["FlatBlenderProp"]["entity_id"] == "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        assert parsed["materials"]["RelicMat"]["material_graph_uri"] == "../materials/relic.stmat"
        assert len(parsed["colliders"]) == 1 and parsed["colliders"][0]["kind"] == "UBX"

        mock_obj: dict[str, Any] = {}
        stamped = stamp_stratum_custom_properties(mock_obj, parsed["nodes"]["HeroRelic"])
        assert stamped == 4
        assert mock_obj["stratum_entity_id"] == "11111111-2222-4333-8444-555555555555"
        assert mock_obj["stratum_material_graph"] == "../materials/relic.stmat"
        assert mock_obj["stratum_anim_graph"] == "../animations/relic.stanim"
        assert mock_obj["stratum_prefab_uri"] == "../prefabs/relic.stprefab"

        # Malformed / truncated GLB must raise ValueError cleanly
        bad_glb = Path(tmpdir) / "truncated.glb"
        bad_glb.write_bytes(b"glTF\x02\x00\x00\x00\xff\x00\x00\x00")
        rejected = False
        try:
            read_glb_stratum_extras(bad_glb)
        except ValueError:
            rejected = True
        assert rejected, "Truncated GLB should raise ValueError"

        # 5. Hash-skip cache verification
        cache = ExportHashCache()
        sha1 = compute_file_sha256(glb_file)
        key1 = cache.make_key(tmpdir, "scene", "Citadel", "none", 0, True)
        assert not cache.should_skip(key1, sha1)
        cache.record_success(key1, sha1)
        assert cache.should_skip(key1, sha1)
        key2 = cache.make_key(tmpdir, "scene", "Citadel", "bc3", 0, True)
        assert not cache.should_skip(key2, sha1)
        glb_file.write_bytes(glb_bytes + b"\x00\x00\x00\x00")
        sha2 = compute_file_sha256(glb_file)
        assert sha2 != sha1 and not cache.should_skip(key1, sha2)

        # 6. Pre-export validator (scale, UVs, colliders, PBR/ORM)
        mat_warns = {
            "MetalPanel": validate_material_pbr_links(
                material_name="MetalPanel",
                has_principled=True,
                has_base_color_tex=True,
                has_normal_tex=True,
                has_normal_map_node=False,
                has_roughness_tex=True,
                has_metallic_tex=True,
                has_ao_output=False,
            )
        }
        assert len(mat_warns["MetalPanel"]) == 2

        clean_rep = validate_export_scene(
            [
                SceneObjectSpec(name="Crate", scale=(1.0, 1.0, 1.0), has_uv_layer=True, vertex_count=24),
                SceneObjectSpec(name="UBX_Crate", parent_name="Crate", vertex_count=8),
                SceneObjectSpec(name="USP_Crate_01", parent_name="Crate", vertex_count=32),
                SceneObjectSpec(name="Pillar_01", scale=(1.0, 1.0, 1.0), has_uv_layer=True, vertex_count=24),
                SceneObjectSpec(name="UBX_Pillar_01", parent_name="", vertex_count=8),
            ]
        )
        assert clean_rep.ok and len(clean_rep.warnings) == 0, f"Unexpected warnings: {clean_rep.warnings}"
        assert clean_rep.mesh_count == 2 and clean_rep.collider_count == 3

        bad_rep = validate_export_scene(
            [
                SceneObjectSpec(name="BadScale", scale=(1.0, 0.0, 1.0), has_uv_layer=False, vertex_count=8),
                SceneObjectSpec(name="NonUniform", scale=(2.0, 1.0, 1.0), has_uv_layer=True, vertex_count=8),
                SceneObjectSpec(name="ubx_lowercase", vertex_count=8),
                SceneObjectSpec(name="UCX_OrphanMesh", vertex_count=0),
                SceneObjectSpec(name="UBXNoUnderscore", vertex_count=8),
            ],
            mat_warns,
        )
        assert not bad_rep.ok
        assert len(bad_rep.errors) >= 3  # zero scale + lowercase ubx_ + empty collider mesh
        assert len(bad_rep.warnings) >= 5  # missing UV + non-uniform + typo + orphan + 2 mat warns

        # 7. Non-blocking AsyncStratumImportJob + JSON diff summary parsing
        fake_payload = json.dumps(
            {
                "ok": True,
                "asset_name": "TestProp",
                "output_path": "/work/TestProp.stscene",
                "entity_count": 3,
                "mesh_count": 2,
                "texture_count": 1,
                "collider_count": 2,
                "skin_count": 0,
                "diff": {
                    "added_entities": ["ChildNew"],
                    "updated_entities": [{"entity_name": "Crate"}],
                    "removed_entities": [],
                    "preserved_override_count": 4,
                },
            }
        )
        job = AsyncStratumImportJob(
            [sys.executable, "-c", f"import sys; sys.stdout.write({fake_payload!r})"],
            timeout_sec=10.0,
        )
        assert job.start()
        deadline = time.monotonic() + 10.0
        while not job.poll():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert job.ok and job.payload is not None
        assert "diff=+1/~1/-0 kept=4" in job.message
        assert "colliders=2" in job.message

        # 8. Large >128KB stdout must NOT deadlock OS pipe buffers, and cancel() must reap & close FDs!
        big_entities = [f"Ent_{i:05d}" for i in range(15000)]
        big_payload = json.dumps(
            {
                "ok": True,
                "asset_name": "HugeScene",
                "output_path": "/work/HugeScene.stscene",
                "entity_count": len(big_entities),
                "mesh_count": 100,
                "texture_count": 10,
                "collider_count": 50,
                "skin_count": 0,
                "diff": {
                    "added_entities": big_entities,
                    "updated_entities": [],
                    "removed_entities": [],
                    "preserved_override_count": 0,
                },
            }
        )
        assert len(big_payload) > 128 * 1024
        big_script = Path(tmpdir) / "emit_big_json.py"
        big_script.write_text(f"import sys\nsys.stdout.write({big_payload!r})\n", encoding="utf-8")
        big_job = AsyncStratumImportJob([sys.executable, str(big_script)], timeout_sec=10.0)
        assert big_job.start()
        deadline = time.monotonic() + 10.0
        while not big_job.poll():
            assert time.monotonic() < deadline, "AsyncStratumImportJob deadlocked on >128KB stdout"
            time.sleep(0.01)
        assert big_job.ok and big_job.payload is not None
        assert len(big_job.payload["diff"]["added_entities"]) == 15000
        assert big_job._stdout_file is None and big_job._stderr_file is None and big_job._proc is None

        cancel_job = AsyncStratumImportJob([sys.executable, "-c", "import time; time.sleep(30)"], timeout_sec=30.0)
        assert cancel_job.start()
        cancel_job.cancel()
        assert cancel_job.finished and cancel_job._proc is None
        assert cancel_job._stdout_file is None and cancel_job._stderr_file is None

        # Missing CLI binary returns clean failure without raising
        ok, msg, payload = run_stratum_import([os.path.join(tmpdir, "nonexistent_stratum_cli")])
        assert not ok and "not found" in msg.lower() and payload is None

        bad_job = AsyncStratumImportJob([os.path.join(tmpdir, "nonexistent_stratum_cli")])
        assert not bad_job.start() and bad_job.finished and not bad_job.ok

    print("stratum_bridge.py self-test PASSED")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_run_self_test())
    if HAS_BPY:
        register()
