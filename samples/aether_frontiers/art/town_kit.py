"""Builds the Aether Frontiers town kit in Blender and writes it as one `.glb`, one top-level object per piece.

    blender --background --factory-startup --python-exit-code 3 --python town_kit.py -- <out.glb> [<preview folder>]

Needs BlenderAgent (https://github.com/bwiemz/Ai_assisted_blender) for `agent.building`, `agent.landmarks` and
`agent.texgraph`. `cook_kit.sh` runs this and turns the result into prefabs with `stratum import --as kit`.

Every piece stands on z = 0 around its own origin and looks along -Y, which the engine sees as +Z. Walls and gates run
along Y, with their outer side towards +X.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import bmesh  # pyright: ignore[reportMissingImports]  # only exists inside Blender
import bpy  # pyright: ignore[reportMissingImports]  # only exists inside Blender
from mathutils import Vector  # pyright: ignore[reportMissingImports]  # only exists inside Blender

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import itertools

from agent import building, landmarks  # pyright: ignore[reportMissingImports]  # only exists inside Blender

import town_textures

Point = Sequence[float]


@dataclass(frozen=True)
class Surface:
    """A material: a texture of `town_textures` in a tint, or a plain colour when it has none."""

    texture: str | None
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    roughness: float = 0.5
    metallic: float = 0.0
    glow: float = 0.0


SURFACES: dict[str, Surface] = {
    "plaster_cream": Surface("plaster"),
    "plaster_ochre": Surface("plaster", (1.0, 0.80, 0.52)),
    "plaster_rose": Surface("plaster", (0.95, 0.74, 0.64)),
    "stone": Surface("stone"),
    "stone_trim": Surface("cut_stone"),
    "roof_red": Surface("roof_red"),
    "roof_slate": Surface("roof_slate"),
    "beam": Surface("beam"),
    "planks": Surface("planks"),
    "cobble": Surface("cobble"),
    "cloth_white": Surface("cloth"),
    "cloth_red": Surface("cloth", (0.42, 0.04, 0.035)),
    "apple": Surface(None, (0.36, 0.05, 0.03), roughness=0.4),
    "bread": Surface(None, (0.50, 0.27, 0.10), roughness=0.8),
    "cabbage": Surface(None, (0.20, 0.33, 0.09), roughness=0.7),
    "cloth_blue": Surface("cloth", (0.035, 0.09, 0.28)),
    "iron": Surface(None, (0.045, 0.045, 0.05), roughness=0.55, metallic=0.9),
    "glass": Surface(None, (0.03, 0.045, 0.055), roughness=0.12),
    "lamp": Surface(None, (1.0, 0.62, 0.25), roughness=0.4, glow=6.0),
}
GRAINED = ("beam", "planks")


# ------------------------------------------------------------------------------------------------- materials
def _picture(name: str, pixels: town_textures.Image, *, colour: bool) -> bpy.types.Image:
    height, width = pixels.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=False)
    image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    rgba = town_textures.np.ones((height, width, 4), dtype=town_textures.np.float32)
    rgba[..., :3] = pixels[..., :3]
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    return image


def _occlusion_output(tree: bpy.types.NodeTree) -> bpy.types.Node:
    """The node group in which Blender's glTF exporter looks for the occlusion map."""
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    return node


def make_materials() -> dict[str, bpy.types.Material]:
    pictures: dict[str, dict[str, bpy.types.Image]] = {}
    made: dict[str, bpy.types.Material] = {}
    for name, surface in SURFACES.items():
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        material.use_backface_culling = True
        tree = material.node_tree
        shader = tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (*surface.tint, 1.0)
        shader.inputs["Roughness"].default_value = surface.roughness
        shader.inputs["Metallic"].default_value = surface.metallic
        if surface.glow > 0.0:
            shader.inputs["Emission Color"].default_value = (*surface.tint, 1.0)
            shader.inputs["Emission Strength"].default_value = surface.glow
        made[name] = material
        if surface.texture is None:
            continue
        if surface.texture not in pictures:
            pictures[surface.texture] = {
                kind: _picture(f"{surface.texture}_{kind}", pixels, colour=kind == "albedo")
                for kind, pixels in town_textures.draw(surface.texture).items()
            }
        nodes = {}
        for kind, image in pictures[surface.texture].items():
            nodes[kind] = tree.nodes.new("ShaderNodeTexImage")
            nodes[kind].image = image
        if surface.tint == (1.0, 1.0, 1.0):
            tree.links.new(nodes["albedo"].outputs["Color"], shader.inputs["Base Color"])
        else:
            mix = tree.nodes.new("ShaderNodeMix")
            mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
            mix.inputs[0].default_value = 1.0
            mix.inputs[7].default_value = (*surface.tint, 1.0)
            tree.links.new(nodes["albedo"].outputs["Color"], mix.inputs[6])
            tree.links.new(mix.outputs[2], shader.inputs["Base Color"])
        split = tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(nodes["orm"].outputs["Color"], split.inputs["Color"])
        tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
        tree.links.new(split.outputs["Blue"], shader.inputs["Metallic"])
        tree.links.new(split.outputs["Red"], _occlusion_output(tree).inputs["Occlusion"])
        bump = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(nodes["normal"].outputs["Color"], bump.inputs["Color"])
        tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return made


# ------------------------------------------------------------------------------------------------- shapes
class Shape:
    """Collects simple solids, each in one surface, and turns them into an object."""

    def __init__(self) -> None:
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.own_uv = self.bm.faces.layers.int.new("own_uv")
        self.surfaces: list[str] = []

    def _slot(self, surface: str) -> int:
        if surface not in SURFACES:
            raise ValueError(f"unknown surface {surface!r}")
        if surface not in self.surfaces:
            self.surfaces.append(surface)
        return self.surfaces.index(surface)

    def solid(self, surface: str, points: Sequence[Point], faces: Sequence[Sequence[int]], bevel: float = 0.0) -> None:
        """A closed solid from its corners and faces (counter-clockwise seen from outside)."""
        slot = self._slot(surface)
        verts = [self.bm.verts.new(p) for p in points]
        made = [self.bm.faces.new([verts[i] for i in face]) for face in faces]
        for face in made:
            face.material_index, face.smooth = slot, False
        if bevel > 0.0:  # the new faces take the surface of their neighbours
            edges = list(dict.fromkeys(e for f in made for e in f.edges))  # each once, always in the same order
            bmesh.ops.bevel(self.bm, geom=edges, offset=bevel, segments=1, affect="EDGES", clamp_overlap=True, material=-1)

    def box(self, surface: str, low: Point, high: Point, *, bevel: float = 0.0, top: float = 1.0) -> None:
        """An upright box; `top` shrinks its upper face around the middle."""
        cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2
        points = []
        for z, by in ((low[2], 1.0), (high[2], top)):
            for x, y in ((low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])):
                points.append((cx + (x - cx) * by, cy + (y - cy) * by, z))
        self.solid(surface, points, BOX_FACES, bevel)

    def beam(self, surface: str, a: Point, b: Point, wide: float, high: float | None = None, *, bevel: float = 0.0) -> None:
        """A straight beam from `a` to `b`; `high` is its size along the upright direction closest to z."""
        start, end = Vector(a), Vector(b)
        along = (end - start).normalized()
        side = along.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-4 else Vector((1, 0, 0))
        up = side.cross(along).normalized()
        s, u = side * (wide / 2), up * ((high if high is not None else wide) / 2)
        points = [p + d for p in (start, end) for d in (-s - u, s - u, s + u, -s + u)]
        self.solid(surface, points, BOX_FACES, bevel)

    def prism(self, surface: str, outline: Sequence[tuple[float, float]], axis: str, low: float, high: float) -> None:
        """Extends a flat outline along `axis`: (y, z) points along X, or (x, z) points along Y."""
        place: Callable[[float, float, float], Point] = (
            (lambda a, z, t: (t, a, z)) if axis == "X" else (lambda a, z, t: (a, t, z))
        )
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, [*outline[1:], outline[0]], strict=True))
        ring = list(outline) if (area > 0) == (axis == "X") else list(reversed(outline))
        n = len(ring)
        points = [place(a, z, low) for a, z in ring] + [place(a, z, high) for a, z in ring]
        sides = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        self.solid(surface, points, [*sides, tuple(reversed(range(n))), tuple(range(n, 2 * n))])

    def turned(
        self, surface: str, profile: Sequence[tuple[float, float]], *, sides: int, at: Point = (0, 0, 0), smooth: bool = True
    ) -> None:
        """Turns a profile of (radius, z) points around the z axis, from the bottom outside to the top."""
        slot, texture = self._slot(surface), SURFACES[surface].texture
        metres = town_textures.TEXTURES[texture].metres if texture else 1.0
        widest = max(r for r, _ in profile)
        # A whole number of tiles around, so that the texture closes
        around = max(1, round(math.tau * widest / metres)) if texture else 1
        rings = [
            [
                self.bm.verts.new(
                    (at[0] + r * math.cos(math.tau * i / sides), at[1] + r * math.sin(math.tau * i / sides), at[2] + z)
                )
                for i in range(sides)
            ]
            if r > 1e-6
            else [self.bm.verts.new((at[0], at[1], at[2] + z))]
            for r, z in profile
        ]
        run = [0.0]
        for (r0, z0), (r1, z1) in itertools.pairwise(profile):
            run.append(run[-1] + math.hypot(r1 - r0, z1 - z0))
        for k, (lower, upper) in enumerate(itertools.pairwise(rings)):
            for i in range(sides):
                j = i + 1
                corners = [(lower, i, k), (lower, j, k), (upper, j, k + 1), (upper, i, k + 1)]
                if len(lower) == 1:
                    corners = [(lower, 0, k), *corners[2:]]
                elif len(upper) == 1:
                    corners = [*corners[:2], (upper, 0, k + 1)]
                face = self.bm.faces.new([ring[c % len(ring)] for ring, c, _ in corners])
                face.material_index, face.smooth, face[self.own_uv] = slot, smooth, 1
                for loop, (ring, c, level) in zip(face.loops, corners, strict=True):
                    turn = (c if len(ring) > 1 else i + 0.5) / sides
                    loop[self.uv].uv = (turn * around, run[level] / metres)

    def sheet(self, surface: str, rows: Sequence[Sequence[Point]]) -> None:
        """A thin cloth through a grid of points. It gets faces on both sides, because the engine draws only front faces."""
        slot = self._slot(surface)
        for front in (True, False):
            grid = [[self.bm.verts.new(p) for p in row] for row in rows]
            for lower, upper in itertools.pairwise(grid):
                for a, b, c, d in zip(lower, lower[1:], upper[1:], upper, strict=False):
                    face = self.bm.faces.new((a, b, c, d) if front else (d, c, b, a))
                    face.material_index, face.smooth = slot, True

    def object(self, name: str, materials: dict[str, bpy.types.Material]) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for surface in self.surfaces:
            mesh.materials.append(materials[surface])
        made = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(made)
        return made


BOX_FACES = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def lay_uvs(made: bpy.types.Object) -> None:
    """Gives every face the size its texture has in the world: walls upright, roofs up the slope, wood along the grain."""
    mesh = made.data
    layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    for other in [u.name for u in mesh.uv_layers if u.name != "UVMap"]:
        mesh.uv_layers.remove(mesh.uv_layers[other])
    own = mesh.attributes.get("own_uv")
    textures = [SURFACES[m.name].texture for m in mesh.materials]
    for face in mesh.polygons:
        if own is not None and own.data[face.index].value:
            continue
        texture = textures[face.material_index]
        metres = town_textures.TEXTURES[texture].metres if texture else 1.0
        corners = [mesh.vertices[v].co for v in face.vertices]
        normal = face.normal
        if texture in GRAINED:
            edges = [b - a for a, b in zip(corners, [*corners[1:], corners[0]], strict=True)]
            u = max(edges, key=lambda e: e.length)
            u = (u - normal * u.dot(normal)).normalized()
            if max(u, key=abs) < 0.0:
                u = -u
            v = normal.cross(u)
        else:
            up = Vector((0, 0, 1)) if abs(normal.z) < 0.999 else Vector((0, 1, 0))
            v = (up - normal * up.dot(normal)).normalized()
            u = v.cross(normal)
        for loop, corner in zip(face.loop_indices, corners, strict=True):
            layer.data[loop].uv = (corner.dot(u) / metres, corner.dot(v) / metres)


def _face_order(face: bmesh.types.BMFace) -> tuple[float, ...]:
    return (face.material_index, *(round(v, 4) for v in (*face.calc_center_median(), *face.normal, face.calc_area())))


def join(name: str, parts: Sequence[bpy.types.Object]) -> bpy.types.Object:
    """Makes one object of several, with one slot per material."""
    bpy.context.view_layer.update()
    joined = bmesh.new()
    materials: list[bpy.types.Material] = []
    for part in parts:
        mesh = part.data
        mesh.transform(part.matrix_world)
        slots = []
        for material in mesh.materials:
            if material is not None and material not in materials:
                materials.append(material)
            slots.append(materials.index(material) if material is not None else 0)
        for face in mesh.polygons:
            face.material_index = slots[face.material_index]
        joined.from_mesh(mesh)
    for part in parts:
        bpy.data.objects.remove(part)
    # Blender's bevel puts its faces in a random order. Sorted, the same script always cooks the same files.
    place = {face: i for i, face in enumerate(sorted(joined.faces, key=_face_order))}
    joined.faces.sort(key=place.__getitem__)
    mesh = bpy.data.meshes.new(name)
    joined.to_mesh(mesh)
    joined.free()
    used = sorted({face.material_index for face in mesh.polygons})
    for slot in used:
        mesh.materials.append(materials[slot])
    for face in mesh.polygons:
        face.material_index = used.index(face.material_index)
    made = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(made)
    lay_uvs(made)
    return made


# ------------------------------------------------------------------------------------------------- pieces
Materials = dict[str, bpy.types.Material]


def _house_parts(
    materials: Materials,
    *,
    width: float,
    depth: float,
    floors: int,
    roof: str,
    seed: int,
    raise_by: float,
    plaster: str,
    tiles: str,
) -> list[bpy.types.Object]:
    """A timber-framed house by BlenderAgent in the kit's own materials, lifted onto a foundation."""
    x, y = width / 2, depth / 2
    made = building.mass([(-x, -y), (x, -y), (x, y), (-x, y)], floors=floors, style="TIMBER_FRAMED", roof=roof, seed=seed)
    parts = [o for o in made.all_objects if o.type == "MESH"]
    for part in parts:
        mesh = part.data
        if part.name.endswith("_roof"):
            mesh.materials.clear()
            for surface in (tiles, plaster, "beam"):
                mesh.materials.append(materials[surface])
            for face in mesh.polygons:
                up = face.normal.z
                # The slopes are tiled; the big upright faces close the gables, small ones and undersides are wood.
                face.material_index = 0 if up > 0.3 else (1 if abs(up) < 0.1 and face.area > 1.5 else 2)
            continue
        slots = {"wall": plaster, "trim": "beam", "glass": "glass", "frame": "beam", "sign": "planks"}
        kinds = [m.name.split("_")[1] for m in mesh.materials]
        door = len(kinds)
        for i, kind in enumerate(kinds):
            mesh.materials[i] = materials[slots[kind]]
        mesh.materials.append(materials["planks"])
        for face in mesh.polygons:
            if kinds[face.material_index] == "frame" and face.area > 0.7:
                face.material_index = door
    for part in parts:
        for collection in list(part.users_collection):
            collection.objects.unlink(part)
        bpy.context.scene.collection.objects.link(part)
        part.location.z += raise_by
    bpy.data.collections.remove(made)
    shape = Shape()
    _ridge_tiles(shape, next(p for p in parts if "_roof" in p.name), tiles, raise_by, hipped=roof == "HIP")
    return [*parts, shape.object("ridge", materials)]


def _ridge_tiles(shape: Shape, roof: bpy.types.Object, tiles: str, raise_by: float, *, hipped: bool) -> None:
    """Covers the lines where two slopes of a roof meet."""
    slopes = [v for f in roof.data.polygons if f.normal.z > 0.3 for v in f.vertices]
    points = [roof.data.vertices[v].co for v in slopes]
    top, low = max(p.z for p in points), min(p.z for p in points)
    ridge = [p for p in points if p.z > top - 0.02]
    eaves = [p for p in points if p.z < low + 0.02]
    lift = Vector((0, 0, raise_by + 0.02))
    left, right = min(ridge, key=lambda p: p.x), max(ridge, key=lambda p: p.x)
    if (right - left).length > 0.1:
        shape.beam(tiles, left + lift, right + lift, 0.26, 0.14, bevel=0.05)
    if hipped:
        for sx, end in ((-1, left), (1, right)):
            for sy in (-1, 1):
                corner = max(eaves, key=lambda p, sx=sx, sy=sy: p.x * sx + p.y * sy)
                shape.beam(tiles, end + lift, corner + lift, 0.2, 0.1, bevel=0.03)


def _foundation(shape: Shape, width: float, depth: float, high: float, step: float) -> None:
    """A stone base that reaches into the ground, with a step in front of each side's doors."""
    x, y = width / 2 + 0.22, depth / 2 + 0.22
    shape.box("stone", (-x, -y, -0.6), (x, y, high), bevel=0.03)
    if step > 0.0:
        shape.box("stone_trim", (-x * 0.72, -y - step, -0.6), (x * 0.72, -y + 0.05, high * 0.5), bevel=0.03)


def _chimney(shape: Shape, x: float, y: float, low: float, high: float) -> None:
    shape.box("stone", (x - 0.42, y - 0.42, low), (x + 0.42, y + 0.42, high - 0.18), bevel=0.02)
    shape.box("stone_trim", (x - 0.52, y - 0.52, high - 0.18), (x + 0.52, y + 0.52, high), bevel=0.03)
    for dx in (-0.18, 0.18):
        shape.turned(
            "roof_red", [(0.13, 0.0), (0.11, 0.38), (0.08, 0.38), (0.08, 0.1)], sides=10, at=(x + dx, y, high - 0.02)
        )


def _crate(shape: Shape, x: float, y: float, z: float, size: float) -> None:
    h = size / 2
    shape.box("planks", (x - h, y - h, z), (x + h, y + h, z + size * 0.9))
    for dx in (-1, 1):
        for dy in (-1, 1):
            cx, cy = x + dx * h * 0.94, y + dy * h * 0.94
            shape.box("beam", (cx - 0.035, cy - 0.035, z), (cx + 0.035, cy + 0.035, z + size * 0.94))


def _barrel(shape: Shape, x: float, y: float, z: float, radius: float, high: float) -> None:
    shape.turned(
        "planks",
        [
            (radius * 0.82, 0.0),
            (radius * 0.97, high * 0.3),
            (radius, high * 0.5),
            (radius * 0.97, high * 0.7),
            (radius * 0.82, high),
            (radius * 0.74, high),
            (radius * 0.74, high * 0.95),
            (0.0, high * 0.95),
        ],
        sides=14,
        at=(x, y, z),
    )
    for level in (0.2, 0.8):
        r = radius * 0.945
        shape.turned(
            "iron",
            [
                (r, high * level - 0.03),
                (r + 0.015, high * level - 0.03),
                (r + 0.015, high * level + 0.03),
                (r, high * level + 0.03),
            ],
            sides=14,
            at=(x, y, z),
            smooth=False,
        )


def _banner(shape: Shape, surface: str, top: Point, wide: float, long: float, out: tuple[float, float]) -> None:
    """A hanging cloth with a swallow-tail end; `out` is the direction it faces."""
    side = Vector((-out[1], out[0], 0.0))
    face = Vector((out[0], out[1], 0.0))
    rows = []
    for k in range(7):
        t = k / 6
        row = []
        for i in range(5):
            s = i / 2 - 1.0
            drop = long * t - (0.3 * wide * (1.0 - abs(s)) if k == 6 else 0.0)
            wave = 0.05 * math.sin(3.0 * t * math.pi + s * 1.3) * t
            row.append(Vector(top) + side * (s * wide / 2) + face * wave - Vector((0, 0, drop)))
        rows.append(row)
    shape.sheet(surface, rows)
    a, b = Vector(top) - side * (wide / 2 + 0.12), Vector(top) + side * (wide / 2 + 0.12)
    shape.beam("iron", a, b, 0.05)


def house_gabled(materials: Materials) -> list[bpy.types.Object]:
    shape = Shape()
    _foundation(shape, 8.0, 6.5, 0.35, 0.45)
    _chimney(shape, 2.3, 1.1, 5.2, 8.95)
    return [
        *_house_parts(
            materials,
            width=8.0,
            depth=6.5,
            floors=2,
            roof="GABLE",
            seed=3,
            raise_by=0.35,
            plaster="plaster_cream",
            tiles="roof_red",
        ),
        shape.object("extra", materials),
    ]


def house_low(materials: Materials) -> list[bpy.types.Object]:
    shape = Shape()
    _foundation(shape, 7.0, 6.0, 0.35, 0.45)
    _chimney(shape, -2.0, 0.9, 2.6, 6.0)
    # A lean-to for firewood on the left side
    for y in (-1.6, 1.6):
        shape.beam("beam", (-5.0, y, -0.4), (-5.0, y, 1.9), 0.16)
        shape.beam("beam", (-5.1, y, 1.95), (-3.75, y, 2.55), 0.12)
    shape.prism("roof_red", [(-5.3, 1.92), (-3.62, 2.66), (-3.62, 2.78), (-5.3, 2.04)], "Y", -2.0, 2.0)
    for row in range(5):
        for k in range(9 - row % 2):
            y = -1.25 + 0.3 * k + 0.15 * (row % 2)
            shape.beam("beam", (-4.75, y, 0.14 + 0.25 * row), (-3.8, y, 0.14 + 0.25 * row), 0.24, bevel=0.06)
    return [
        *_house_parts(
            materials,
            width=7.0,
            depth=6.0,
            floors=1,
            roof="GABLE",
            seed=5,
            raise_by=0.35,
            plaster="plaster_ochre",
            tiles="roof_red",
        ),
        shape.object("extra", materials),
    ]


def house_slate(materials: Materials) -> list[bpy.types.Object]:
    shape = Shape()
    _foundation(shape, 7.2, 6.4, 0.35, 0.45)
    _chimney(shape, -1.6, 1.4, 5.4, 8.6)
    return [
        *_house_parts(
            materials,
            width=7.2,
            depth=6.4,
            floors=2,
            roof="HIP",
            seed=11,
            raise_by=0.35,
            plaster="plaster_rose",
            tiles="roof_slate",
        ),
        shape.object("extra", materials),
    ]


def town_hall(materials: Materials) -> list[bpy.types.Object]:
    shape = Shape()
    _foundation(shape, 14.0, 10.0, 0.6, 0.0)
    for k in range(3):  # broad steps towards the plaza
        shape.box(
            "stone_trim", (-3.2 - 0.4 * k, -5.55 - 0.42 * (k + 1), -0.6), (3.2 + 0.4 * k, -5.1, 0.6 - 0.2 * k), bevel=0.03
        )
    # A bell turret on the ridge
    z = 11.4
    shape.box("planks", (-1.25, -1.25, z), (1.25, 1.25, z + 1.3), bevel=0.02)
    for sx in (-1, 1):
        for sy in (-1, 1):
            shape.beam("beam", (sx * 1.1, sy * 1.1, z + 1.25), (sx * 1.1, sy * 1.1, z + 3.0), 0.2)
    shape.box("beam", (-1.35, -1.35, z + 1.3), (1.35, 1.35, z + 1.45), bevel=0.02)
    shape.box("beam", (-1.35, -1.35, z + 2.95), (1.35, 1.35, z + 3.1), bevel=0.02)
    top = z + 3.1
    shape.solid(
        "roof_slate",
        [(-1.6, -1.6, top), (1.6, -1.6, top), (1.6, 1.6, top), (-1.6, 1.6, top), (0, 0, top + 2.5)],
        [(3, 2, 1, 0), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    )
    shape.turned("iron", [(0.05, 0.0), (0.05, 0.9), (0.0, 1.0)], sides=8, at=(0, 0, top + 2.4))
    shape.turned("iron", [(0.46, 0.0), (0.40, 0.1), (0.30, 0.42), (0.20, 0.62), (0.0, 0.68)], sides=16, at=(0, 0, z + 2.05))
    for x in (-4.9, 4.9):
        _banner(shape, "cloth_blue", (x, -5.72, 8.0), 1.1, 3.4, (0.0, -1.0))
    return [
        *_house_parts(
            materials,
            width=14.0,
            depth=10.0,
            floors=3,
            roof="HIP",
            seed=1,
            raise_by=0.6,
            plaster="plaster_cream",
            tiles="roof_slate",
        ),
        shape.object("extra", materials),
    ]


def _stall(materials: Materials, colour: str, mirrored: bool) -> list[bpy.types.Object]:
    shape = Shape()
    m = -1.0 if mirrored else 1.0
    for x in (-1.55, 1.55):
        shape.beam("beam", (x, -1.0, -0.4), (x, -1.0, 2.25), 0.12)
        shape.beam("beam", (x, 1.0, -0.4), (x, 1.0, 2.75), 0.12)
        shape.beam("beam", (x, -1.45, 2.16), (x, 1.05, 2.78), 0.09)
    for y, z in ((-1.0, 2.2), (1.0, 2.7)):
        shape.beam("beam", (-1.7, y, z), (1.7, y, z), 0.09)
    stripes = 8
    for k in range(stripes):  # an awning that sags between its beams, with a short valance in front
        x0, x1 = -1.75 + 3.5 * k / stripes, -1.75 + 3.5 * (k + 1) / stripes
        rows = [[(x, -1.5, 1.93 - 0.05 * (k % 2)) for x in (x0, x1)]]
        for i in range(7):
            t = i / 6
            sag = 0.12 * math.sin(math.pi * t)
            rows.append([(x, -1.48 + 2.56 * t, 2.2 + 0.63 * t - sag) for x in (x0, x1)])
        shape.sheet(colour if k % 2 == 0 else "cloth_white", rows)
    shape.box("planks", (-1.5, -1.0, 0.86), (1.5, -0.35, 0.94), bevel=0.01)
    shape.box("planks", (-1.45, -0.94, 0.0), (1.45, -0.88, 0.86))
    for x in (-1.4, 1.4):
        shape.beam("beam", (x, -0.45, -0.1), (x, -0.45, 0.86), 0.1)
    shape.box("planks", (-1.5, 0.55, 1.2), (1.5, 0.95, 1.26))
    _crate(shape, m * 0.95, 0.35, 0.0, 0.62)
    _crate(shape, m * 0.9, 0.38, 0.56, 0.45)
    _barrel(shape, m * -1.0, 0.35, 0.0, 0.3, 0.85)
    goods = ("bread", "cabbage", "apple")
    for k in range(3):  # open boxes of fruit and bread on the counter
        x = m * (-0.95 + 0.95 * k)
        shape.box("planks", (x - 0.36, -0.95, 0.94), (x + 0.36, -0.42, 1.06))
        for i in range(8):
            shape.turned(
                goods[k],
                [(0.0, -0.08), (0.062, -0.05), (0.08, 0.0), (0.062, 0.05), (0.0, 0.08)],
                sides=8,
                at=(x - 0.25 + 0.165 * (i % 4), -0.82 + 0.24 * (i // 4), 1.1 + 0.02 * (i % 3)),
            )
    return [shape.object("stall", materials)]


def watchtower(materials: Materials) -> list[bpy.types.Object]:
    made = landmarks.build("WATCHTOWER", size=0.5)
    parts = [o for o in made.all_objects if o.type == "MESH"]
    surfaces = {"Stone": "stone", "Trim": "stone_trim", "Roof": "roof_slate", "Wood": "beam"}
    for part in parts:
        for i, material in enumerate(part.data.materials):
            if material is not None:
                part.data.materials[i] = materials[surfaces[material.name.split()[1].split(".")[0]]]
        for collection in list(part.users_collection):
            collection.objects.unlink(part)
        bpy.context.scene.collection.objects.link(part)
    bpy.data.collections.remove(made)
    shape = Shape()
    shape.box("stone", (-2.05, -2.05, -0.6), (2.05, 2.05, 0.3), bevel=0.04)
    return [*parts, shape.object("extra", materials)]


WALL_LENGTH = 8.0


def town_wall(materials: Materials) -> list[bpy.types.Object]:
    shape = Shape()
    half = WALL_LENGTH / 2
    shape.prism(
        "stone",
        [(-0.9, -0.6), (0.9, -0.6), (0.9, 0.35), (0.72, 0.6), (0.72, 3.15), (-0.72, 3.15), (-0.72, 0.6), (-0.9, 0.35)],
        "Y",
        -half,
        half,
    )
    shape.box("stone_trim", (-0.84, -half, 3.15), (0.84, half, 3.3))
    shape.box("stone", (0.42, -half, 3.3), (0.8, half, 3.66))  # the parapet on the outer side
    merlons = 5
    pitch = WALL_LENGTH / merlons
    for k in range(merlons):
        y = -half + pitch * (k + 0.5)
        shape.box("stone", (0.42, y - 0.5, 3.66), (0.8, y + 0.5, 4.1))
        shape.box("stone_trim", (0.36, y - 0.55, 4.1), (0.86, y + 0.55, 4.2), bevel=0.03)
    for y in (-half + 1.6, half - 1.6):  # buttresses
        shape.prism("stone", [(0.6, -0.6), (1.1, -0.6), (1.1, 1.8), (0.6, 2.7)], "Y", y - 0.45, y + 0.45)
    shape.beam("beam", (-0.78, -half, 3.5), (-0.78, half, 3.5), 0.08)  # a handrail on the inner side
    for k in range(4):
        y = -half + 1.0 + 2.0 * k
        shape.beam("beam", (-0.78, y, 3.2), (-0.78, y, 3.52), 0.1)
    return [shape.object("wall", materials)]


GATE_LENGTH = 22.6  # between the middles of its two towers


def town_gate(materials: Materials) -> list[bpy.types.Object]:
    """A flat stone arch over the road, carrying the wall walk from tower to tower."""
    shape = Shape()
    half, opening, spring, crown, deck = GATE_LENGTH / 2, 8.7, 3.0, 6.3, 7.3
    steps = 28
    rise = crown - spring
    radius = (opening**2 + rise**2) / (2 * rise)

    def under(y: float) -> float:
        return crown - radius + math.sqrt(radius**2 - y**2)

    ring = [-opening + 2 * opening * k / steps for k in range(steps + 1)]
    for a, b in itertools.pairwise(ring):  # the masonry above the arch
        shape.prism("stone", [(a, under(a)), (b, under(b)), (b, deck), (a, deck)], "X", -1.0, 1.0)
    stones = 21
    for k in range(stones):  # the ring of cut stones around it, which stand out a little
        a, b = (math.asin(opening / radius) * (2 * (k + d) / stones - 1) for d in (0.0, 1.0))
        inner, outer = radius - 0.05, radius + (0.85 if k == stones // 2 else 0.62)
        joint = 0.012 / radius
        corners = [
            (r * math.sin(angle), crown - radius + r * math.cos(angle))
            for r, angle in ((inner, a + joint), (inner, b - joint), (outer, b - joint), (outer, a + joint))
        ]
        out = 1.16 if k == stones // 2 else 1.08
        shape.prism("stone_trim", corners, "X", -out, out)
    for side in (-1, 1):
        y0, y1 = sorted((side * opening, side * half))
        shape.box("stone", (-1.0, y0, -0.6), (1.0, y1, deck))
        foot = sorted((side * (opening - 0.12), side * (opening + 1.0)))
        shape.box("stone_trim", (-1.15, foot[0], -0.6), (1.15, foot[1], 0.7), bevel=0.04)
        shape.box("stone_trim", (-1.15, foot[0], spring - 0.28), (1.15, foot[1], spring), bevel=0.04)
    shape.box("stone_trim", (-1.15, -half, deck), (1.15, half, deck + 0.18))
    for x in (-0.95, 0.95):
        shape.box("stone", (x - 0.17, -half, deck + 0.18), (x + 0.17, half, deck + 0.55))
        merlons = 11
        pitch = 2 * (half - 1.9) / merlons
        for k in range(merlons):
            y = -half + 1.9 + pitch * (k + 0.5)
            shape.box("stone", (x - 0.17, y - 0.52, deck + 0.55), (x + 0.17, y + 0.52, deck + 1.05))
            shape.box("stone_trim", (x - 0.23, y - 0.57, deck + 1.05), (x + 0.23, y + 0.57, deck + 1.15), bevel=0.02)
    for x in (-1.24, 1.24):
        _banner(shape, "cloth_blue", (x, -6.6, 6.9), 1.2, 3.0, (math.copysign(1.0, x), 0.0))
        _banner(shape, "cloth_blue", (x, 6.6, 6.9), 1.2, 3.0, (math.copysign(1.0, x), 0.0))
    return [shape.object("gate", materials)]


PAVING_RADIUS = 11.5


def _paving(shape: Shape) -> None:
    """The paved middle of the plaza: cobbles with two rings of cut stone, just above the ground."""
    sides = 56

    def ring(surface: str, inner: float, outer: float, low: float, high: float) -> None:
        for k in range(sides):
            a, b = math.tau * k / sides, math.tau * (k + 1) / sides
            corners = [(r * math.cos(t), r * math.sin(t)) for r, t in ((inner, a), (outer, a), (outer, b), (inner, b))]
            shape.solid(
                surface, [(x, y, z) for z in (low, high) for x, y in corners], (BOX_FACES[1], BOX_FACES[3], BOX_FACES[5])
            )

    ring("cobble", 2.0, 5.6, -0.3, 0.05)
    ring("stone_trim", 5.6, 6.1, -0.3, 0.07)
    ring("cobble", 6.1, PAVING_RADIUS, -0.3, 0.05)
    ring("stone_trim", PAVING_RADIUS, PAVING_RADIUS + 0.45, -0.3, 0.08)


def plaza_well(materials: Materials) -> list[bpy.types.Object]:
    """The well and the paving around it. The town keeps only the well's own space free, so its size leaves the paving out."""
    shape = Shape()
    _paving(shape)
    shape.turned("cobble", [(2.2, -0.5), (2.2, 0.12), (2.12, 0.18), (0.0, 0.18)], sides=28, smooth=False)
    shape.turned("stone", [(1.35, 0.1), (1.3, 0.2), (1.22, 0.85), (1.22, 0.9)], sides=28)
    shape.turned(
        "stone_trim",
        [(1.36, 0.88), (1.38, 0.92), (1.38, 1.02), (1.34, 1.06), (0.92, 1.06), (0.92, 0.88)],
        sides=28,
        smooth=False,
    )
    shape.turned("stone", [(0.95, 1.0), (0.95, 0.35)], sides=28)
    shape.turned("glass", [(0.95, 0.45), (0.0, 0.45)], sides=28, smooth=False)
    for x in (-1.14, 1.14):
        shape.beam("beam", (x, 0, 0.9), (x, 0, 2.95), 0.18, bevel=0.015)
        for y in (-1, 1):
            shape.beam("beam", (x, 0, 2.35), (x, y * 0.75, 2.83), 0.09)
    shape.beam("beam", (-1.5, 0, 3.55), (1.5, 0, 3.55), 0.14)
    for x in (-1.14, 1.14):
        shape.prism("planks", [(-0.95, 2.78), (0.95, 2.78), (0.0, 3.55)], "X", x - 0.05, x + 0.05)
    for side in (-1, 1):
        slope = [(0.0, 3.6), (side * 1.25, 2.6), (side * 1.25, 2.7), (0.0, 3.72)]
        shape.prism("roof_red", slope, "X", -1.6, 1.6)
    shape.beam("beam", (-1.1, 0, 2.1), (1.1, 0, 2.1), 0.22, bevel=0.06)
    shape.beam("iron", (1.2, 0, 2.1), (1.45, 0, 2.1), 0.05)
    shape.beam("iron", (1.45, 0, 2.1), (1.45, 0, 1.75), 0.05)
    shape.beam("iron", (0.25, 0, 2.05), (0.25, 0, 1.62), 0.03)
    shape.turned("planks", [(0.15, 0.0), (0.2, 0.34), (0.17, 0.34), (0.14, 0.05), (0.0, 0.05)], sides=12, at=(0.25, 0, 1.26))
    return [shape.object("well", materials)]


def street_lantern(materials: Materials) -> list[bpy.types.Object]:
    shape = Shape()
    shape.box("stone_trim", (-0.24, -0.24, -0.4), (0.24, 0.24, 0.4), bevel=0.03, top=0.8)
    shape.beam("beam", (0, 0, 0.35), (0, 0, 2.95), 0.13, bevel=0.015)
    shape.beam("beam", (0, 0.1, 2.85), (0, -0.55, 2.85), 0.1, bevel=0.01)
    shape.beam("beam", (0, 0, 2.45), (0, -0.38, 2.82), 0.07)
    at = (0.0, -0.45)
    shape.beam("iron", (*at, 2.82), (*at, 2.68), 0.025)
    shape.box("iron", (at[0] - 0.15, at[1] - 0.15, 2.6), (at[0] + 0.15, at[1] + 0.15, 2.7), top=0.25)
    shape.box("lamp", (at[0] - 0.095, at[1] - 0.095, 2.26), (at[0] + 0.095, at[1] + 0.095, 2.6))
    shape.box("iron", (at[0] - 0.13, at[1] - 0.13, 2.2), (at[0] + 0.13, at[1] + 0.13, 2.26))
    for dx in (-0.11, 0.11):
        for dy in (-0.11, 0.11):
            shape.beam("iron", (at[0] + dx, at[1] + dy, 2.24), (at[0] + dx, at[1] + dy, 2.62), 0.022)
    return [shape.object("lantern", materials)]


PIECES: dict[str, Callable[[Materials], list[bpy.types.Object]]] = {
    "TownHall": town_hall,
    "HouseGabled": house_gabled,
    "HouseLow": house_low,
    "HouseSlate": house_slate,
    "StallRed": lambda m: _stall(m, "cloth_red", mirrored=False),
    "StallBlue": lambda m: _stall(m, "cloth_blue", mirrored=True),
    "Watchtower": watchtower,
    "TownWall": town_wall,
    "TownGate": town_gate,
    "PlazaWell": plaza_well,
    "StreetLantern": street_lantern,
}


def main(arguments: Sequence[str]) -> None:
    if not arguments:
        raise SystemExit("usage: town_kit.py -- <out.glb> [<preview folder>]")
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    materials = make_materials()
    made: list[bpy.types.Object] = []
    for name, build in PIECES.items():
        piece = join(name, build(materials))
        size = [round(v, 2) for v in piece.dimensions]
        triangles = sum(len(f.vertices) - 2 for f in piece.data.polygons)
        print(f"PIECE {name}: {size} m, {triangles} triangles, {len(piece.data.materials)} materials")
        made.append(piece)
    if len(arguments) > 1:
        import preview

        preview.pictures(made, Path(arguments[1]))
    out = Path(arguments[0]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_apply=True,
        export_yup=True,
        export_image_format="AUTO",
        export_animations=False,
        export_skins=False,
        export_morph=False,
    )
    print(f"WROTE {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
