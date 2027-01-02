"""Builds the Aether Frontiers nature kit in Blender and writes it as one `.glb`, one object per kind of plant or rock.

    blender --background --factory-startup --python-exit-code 3 --python nature_kit.py -- <out.glb> [<preview folder>]

Needs BlenderAgent (https://github.com/bwiemz/Ai_assisted_blender) for `agent.rocks` and `agent.texgraph`.
`cook_kit.sh` runs this and cooks the result for the scatter rules of `../world/aether_frontiers.stpcg`.

The engine's foliage system draws a kind with one mesh, one picture and no levels of detail, thousands of times. So every
piece has one material and as few triangles as its silhouette allows. Rocks and ruins reach below z = 0, because they
also stand on slopes.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import bmesh  # pyright: ignore[reportMissingImports]  # only exists inside Blender
import bpy  # pyright: ignore[reportMissingImports]  # only exists inside Blender
from mathutils import Matrix, Vector  # pyright: ignore[reportMissingImports]  # only exists inside Blender

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

from agent import rocks  # pyright: ignore[reportMissingImports]  # only exists inside Blender

import nature_textures
import town_textures
from town_kit import BOX_FACES

GOLDEN_TURN = math.radians(137.508)


class Model:
    """A mesh with one material whose faces carry their own texture coordinates and, where given, their own normals."""

    def __init__(self) -> None:
        self.points: list[Vector] = []
        self.normals: list[Vector | None] = []
        self.faces: list[tuple[int, ...]] = []
        self.uvs: list[tuple[tuple[float, float], ...]] = []
        self.smooth: list[bool] = []

    def point(self, at: Vector, normal: Vector | None = None) -> int:
        self.points.append(at.copy())
        self.normals.append(normal.normalized() if normal is not None else None)
        return len(self.points) - 1

    def face(self, corners: Sequence[int], uvs: Sequence[tuple[float, float]], *, smooth: bool = True) -> None:
        self.faces.append(tuple(corners))
        self.uvs.append(tuple(uvs))
        self.smooth.append(smooth)

    def grid(
        self,
        rows: Sequence[Sequence[Vector]],
        uvs: Sequence[Sequence[tuple[float, float]]],
        normals: Sequence[Sequence[Vector]] | None = None,
        *,
        both_sides: bool = False,
    ) -> None:
        """A sheet through rows of points, whose front is where the rows run counter-clockwise upwards."""
        for back in (False, True) if both_sides else (False,):
            made = [
                [self.point(p, normals[r][c] if normals is not None else None) for c, p in enumerate(row)]
                for r, row in enumerate(rows)
            ]
            for r in range(len(rows) - 1):
                for c in range(len(rows[r]) - 1):
                    ring = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
                    if back:
                        ring.reverse()
                    self.face([made[i][j] for i, j in ring], [uvs[i][j] for i, j in ring])

    def tube(
        self, path: Sequence[tuple[Vector, float]], sides: int, strip: tuple[float, float], metres_per_tile: float
    ) -> None:
        """An upright tube through (middle, radius) points, its texture in the strip `strip` of U and repeating along V."""
        rows, uvs, run = [], [], 0.0
        for k, (middle, radius) in enumerate(path):
            if k:
                run += (middle - path[k - 1][0]).length
            turns = [math.tau * i / sides for i in range(sides + 1)]
            rows.append([middle + Vector((math.cos(a), math.sin(a), 0.0)) * radius for a in turns])
            uvs.append([(strip[0] + (strip[1] - strip[0]) * i / sides, run / metres_per_tile) for i in range(sides + 1)])
        outwards = [[(p - path[k][0]).normalized() for p in row] for k, row in enumerate(rows)]
        self.grid(rows, uvs, outwards)

    def solid(
        self, points: Sequence[Vector], faces: Sequence[Sequence[int]], uv: Callable[[Vector, Vector], tuple[float, float]]
    ) -> None:
        """A solid with flat faces; `uv` turns a point and its face's normal into texture coordinates."""
        for face in faces:
            corners = [points[i] for i in face]
            normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalized()
            self.face([self.point(p) for p in corners], [uv(p, normal) for p in corners], smooth=False)

    def add(self, mesh: bpy.types.Mesh, place: Matrix, metres: float) -> None:
        """Takes in another mesh, whose texture coordinates are in metres."""
        layer = mesh.uv_layers.active.data
        turn = place.to_3x3().normalized()
        size = place.median_scale
        for polygon in mesh.polygons:
            corners = [
                self.point(place @ mesh.vertices[v].co, turn @ mesh.corner_normals[loop].vector)
                for v, loop in zip(polygon.vertices, polygon.loop_indices, strict=True)
            ]
            self.face(corners, [tuple(layer[loop].uv * (size / metres)) for loop in polygon.loop_indices])

    def object(self, name: str, material: bpy.types.Material) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([tuple(p) for p in self.points], [], self.faces)
        layer = mesh.uv_layers.new(name="UVMap")
        flat = [uv for face in self.uvs for uv in face]
        for loop, uv in zip(layer.data, flat, strict=True):
            loop.uv = uv
        mesh.polygons.foreach_set("use_smooth", self.smooth)
        mesh.materials.append(material)
        mesh.update()
        if any(n is not None for n in self.normals):
            corners = [
                tuple(own) if (own := self.normals[v]) is not None else tuple(polygon.normal)
                for polygon in mesh.polygons
                for v in polygon.vertices
            ]
            mesh.normals_split_custom_set(corners)
        made = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(made)
        return made


def make_material(name: str, pixels: town_textures.Image, *, roughness: float, cut_out: bool) -> bpy.types.Material:
    height, width = pixels.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=True)
    image.alpha_mode = "CHANNEL_PACKED"  # keep the colour under the transparent parts, or mipmaps get dark edges
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = roughness
    picture = tree.nodes.new("ShaderNodeTexImage")
    picture.image = image
    tree.links.new(picture.outputs["Color"], shader.inputs["Base Color"])
    if cut_out:  # the glTF exporter reads a threshold of one half as "MASK"
        threshold = tree.nodes.new("ShaderNodeMath")
        threshold.operation = "GREATER_THAN"
        threshold.inputs[1].default_value = 0.5
        tree.links.new(picture.outputs["Alpha"], threshold.inputs[0])
        tree.links.new(threshold.outputs["Value"], shader.inputs["Alpha"])
    return material


# ------------------------------------------------------------------------------------------------- plants
def pine() -> Model:
    """A fir of 10 m: a trunk, and whorls of drooping branches that are folded cards."""
    draw, model = random.Random(7), Model()
    height, crown_foot, widest = 10.0, 0.8, 2.6
    trunk = [(Vector((0, 0, -0.5)), 0.34), (Vector((0, 0, 0.15)), 0.24)]
    for k in range(1, 5):
        t = k / 4
        sway = Vector((math.sin(t * 4.1) * 0.06, math.cos(t * 3.3) * 0.05 - 0.05, 0.0))
        trunk.append((Vector((0, 0, 0.15 + (height - 0.65) * t)) + sway, 0.22 * (1.0 - t) + 0.02))
    model.tube(trunk, 7, nature_textures.PINE_BARK, 3.0)

    z, whorl, turn = crown_foot, 0, 0.0
    while z < height - 0.3:
        share = (z - crown_foot) / (height - crown_foot)
        reach = widest * (1.0 - share) ** 0.85 + 0.30
        count = 6 if share < 0.45 else 5 if share < 0.75 else 4
        turn += GOLDEN_TURN
        for i in range(count):
            angle = turn + math.tau * (i + draw.uniform(-0.18, 0.18)) / count
            long = reach * draw.uniform(0.84, 1.12)
            _pine_branch(model, draw, z + draw.uniform(-0.1, 0.1), angle, long, share, (whorl + i) % 2)
        z += 0.52 - 0.26 * share
        whorl += 1
    for i in range(3):  # the leader
        _pine_branch(model, draw, height - 0.72, math.tau * i / 3, 0.9, 1.35, i % 2)
    return model


def _pine_branch(model: Model, draw: random.Random, z: float, angle: float, long: float, share: float, cell: int) -> None:
    out = Vector((math.cos(angle), math.sin(angle), 0.0))
    side = Vector((-out.y, out.x, 0.0))
    up = Vector((0.0, 0.0, 1.0))
    # Old branches hang, young ones rise
    rise = math.radians(-16.0 + 22.0 * max(0.0, share - 0.45) / 0.55 + draw.uniform(-5.0, 5.0))
    if share > 1.0:
        rise = math.radians(74.0)
    half = long * (0.42 + 0.10 * share if share <= 1.0 else 0.25)
    low, high = nature_textures.PINE_CELLS[cell]
    rows, uvs, normals = [], [], []
    for t in (0.0, 0.55, 1.0):
        sag = 0.0 if share > 1.0 else -0.16 * long * t * t
        middle = up * (z + math.sin(rise) * long * t + sag) + out * (math.cos(rise) * long * t)
        fold = up * (-(0.42 + 0.55 * min(1.0, share)) * half)  # steeper at the top, where one sees them from the side
        rows.append([middle + side * half + fold, middle, middle - side * half + fold])
        uvs.append([(low + (high - low) * u, 0.005 + 0.985 * t) for u in (0.02, 0.5, 0.98)])
        # Shade the tree as one soft cone and not as single cards
        soft = out * (0.55 + 0.35 * t) + up * 0.75
        normals.append([soft + side * 0.45, soft, soft - side * 0.45])
    model.grid(rows, uvs, normals)


def grass() -> Model:
    """A patch of tall grass, two metres across: crossing cards that stand in the ground."""
    draw, model = random.Random(11), Model()
    for i in range(13):
        radius = 0.95 * math.sqrt((i + 0.35) / 13)
        where = Vector((math.cos(GOLDEN_TURN * i) * radius, math.sin(GOLDEN_TURN * i) * radius, -0.06))
        facing = draw.uniform(0.0, math.pi)
        along = Vector((math.cos(facing), math.sin(facing), 0.0))
        lean = Vector((draw.uniform(-0.16, 0.16), draw.uniform(-0.16, 0.16), 0.0))
        half = draw.uniform(0.36, 0.48)
        high = draw.uniform(0.62, 0.92) * (1.0 - 0.3 * radius)
        low_u, high_u = nature_textures.GRASS_CELLS[i % 3 == 0]
        rows = [
            [where + lean * t * t + Vector((0, 0, high * t)) + along * half * s for s in (-1.0, 1.0)]
            for t in (0.0, 0.5, 1.0)
        ]
        uvs = [[(low_u + (high_u - low_u) * u, 0.004 + 0.99 * t) for u in (0.01, 0.99)] for t in (0.0, 0.5, 1.0)]
        # Lit like the ground it grows on
        up = [[Vector((0, 0, 1)) + where * 0.25 + along * 0.2 * s for s in (-1.0, 1.0)] for _ in range(3)]
        model.grid(rows, uvs, up, both_sides=True)
    return model


# ------------------------------------------------------------------------------------------------- stones
def _rock(model: Model, kind: str, size: Sequence[float], at: Sequence[float], turn: float, seed: int, **how: float) -> None:
    made = rocks.rock(kind, size=size, seed=seed, facets=int(how.get("facets", 26)), chisel=how.get("chisel", 0.4))
    lean = Matrix.Rotation(math.radians(how.get("lean", 0.0)), 4, "Y")
    place = Matrix.Translation(Vector(at)) @ Matrix.Rotation(math.radians(turn), 4, "Z") @ lean
    model.add(made.data, place, nature_textures.ROCK_METRES)
    mesh = made.data
    bpy.data.objects.remove(made)
    bpy.data.meshes.remove(mesh)


def boulders() -> Model:
    """One large boulder with two small ones at its foot."""
    model = Model()
    _rock(model, "BOULDER", (1.9, 1.5, 1.35), (0, 0, -0.28), 20, 3, facets=34, chisel=0.45)
    _rock(model, "BOULDER", (0.85, 0.7, 0.62), (1.05, -0.45, -0.16), 70, 5, facets=20)
    _rock(model, "SLAB", (0.75, 0.55, 0.4), (-0.75, -0.8, -0.12), 130, 8, facets=14)
    return model


def spires() -> Model:
    """A group of leaning rock pillars, 6 m high, that reaches 1.5 m into the slope."""
    model = Model()
    _rock(model, "CLIFF", (2.7, 2.2, 7.5), (0, 0, -1.5), 15, 12, facets=36, chisel=0.5, lean=4)
    _rock(model, "CLIFF", (2.0, 1.8, 5.6), (1.45, 0.75, -1.5), 80, 14, facets=28, chisel=0.5, lean=8)
    _rock(model, "CLIFF", (1.7, 1.5, 4.0), (-1.25, 0.9, -1.5), 200, 17, facets=24, chisel=0.45, lean=7)
    _rock(model, "BOULDER", (1.3, 1.1, 1.0), (0.7, -1.5, -0.35), 40, 21, facets=20)
    return model


def _stone_uv(point: Vector, normal: Vector) -> tuple[float, float]:
    metres = town_textures.TEXTURES["cut_stone"].metres
    if abs(normal.z) > 0.7:
        return point.x / metres, point.y / metres
    return (point.y if abs(normal.x) > abs(normal.y) else point.x) / metres, point.z / metres


def _block(model: Model, size: Sequence[float], place: Matrix, shift: Vector) -> None:
    """A hewn block standing on z = 0 of `place`; `shift` gives each block its own piece of the texture."""
    bm = bmesh.new()
    x, y, z = size[0] / 2, size[1] / 2, size[2]
    corners = [
        bm.verts.new(p)
        for p in ((-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z))
    ]
    for face in BOX_FACES:
        bm.faces.new([corners[i] for i in face])
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(size) * 0.07, segments=1, affect="EDGES")
    bm.verts.index_update()
    points = [v.co.copy() for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    for face in faces:
        local = [points[i] for i in face]
        normal = (local[1] - local[0]).cross(local[2] - local[0]).normalized()
        model.face([model.point(place @ p) for p in local], [_stone_uv(p + shift, normal) for p in local], smooth=False)


def ruin() -> Model:
    """What is left of a small temple: a stepped floor, four broken columns, a corner of wall and fallen stones."""
    draw, model = random.Random(23), Model()

    def block(size: Sequence[float], at: Sequence[float], turn: float = 0.0, tip: float = 0.0) -> None:
        place = (
            Matrix.Translation(Vector(at))
            @ Matrix.Rotation(math.radians(turn), 4, "Z")
            @ Matrix.Rotation(math.radians(tip), 4, "X")
        )
        _block(model, size, place, Vector([draw.uniform(0, 4) for _ in range(3)]))

    block((6.2, 5.0, 1.5), (0, 0, -1.3))
    block((5.4, 4.2, 0.22), (0, 0, 0.2))
    floor = 0.42
    for (x, y), high in zip(((-2.1, -1.5), (-0.7, -1.5), (0.7, -1.5), (2.1, -1.5)), (3.1, 3.1, 1.25, 2.1), strict=True):
        block((0.78, 0.78, 0.2), (x, y, floor))
        _column(model, Vector((x, y, floor + 0.2)), high, draw)
        if high > 3.0:
            block((0.78, 0.78, 0.22), (x, y, floor + 0.2 + high), turn=draw.uniform(-3, 3))
    block((2.35, 0.62, 0.42), (-1.45, -1.5, floor + 3.52), turn=1.5)
    # The corner of the wall, its courses ending in steps
    for course in range(6):
        z, offset = floor + 0.36 * course, 0.35 * (course % 2)
        for k in range(6 - course):
            block(
                (0.72, 0.5, 0.35),
                (-2.25 + offset + 0.74 * k + draw.uniform(-0.01, 0.01), 1.75, z),
                turn=draw.uniform(-1.5, 1.5),
            )
        for k in range(max(0, 4 - course)):
            block((0.5, 0.72, 0.35), (-2.4, 1.1 - offset * 0.4 - 0.74 * k, z), turn=draw.uniform(-1.5, 1.5))
    for size, at, turn, tip in (
        ((0.72, 0.5, 0.35), (1.3, 0.9, floor + 0.02), 35, 0),
        ((0.72, 0.5, 0.35), (2.0, 1.6, floor + 0.05), 110, 12),
        ((0.9, 0.6, 0.4), (3.5, -0.3, -0.12), 65, 14),
        ((0.7, 0.5, 0.35), (-3.6, -1.9, -0.1), 20, -10),
    ):
        block(size, at, turn, tip)
    _column(model, Vector((1.0, -3.4, 0.16)), 1.7, draw, lying=28.0)
    return model


def _column(model: Model, foot: Vector, high: float, draw: random.Random, lying: float | None = None) -> None:
    """A tapering column of drums with a broken top."""
    metres, sides, z = town_textures.TEXTURES["cut_stone"].metres, 12, 0.0
    place = Matrix.Translation(foot)
    if lying is not None:
        place = place @ Matrix.Rotation(math.radians(lying), 4, "Z") @ Matrix.Rotation(math.radians(90.0), 4, "Y")
    while z < high - 0.05:
        drum = min(0.62, high - z)
        last = z + drum >= high - 0.05 and high < 3.0
        radius = 0.30 - 0.02 * z
        rows, uvs, normals = [], [], []
        shift, slip = draw.uniform(0, 1), Vector((draw.uniform(-0.012, 0.012), draw.uniform(-0.012, 0.012), 0))
        for level, r in ((0.0, radius - 0.02), (0.025, radius), (drum - 0.025, radius), (drum, radius - 0.02)):
            row, uv, out = [], [], []
            for i in range(sides + 1):
                a = math.tau * i / sides
                chip = -0.22 * (0.5 + 0.5 * math.sin(a * 1.0 + 1.1)) if last and level > 0.1 else 0.0
                direction = Vector((math.cos(a), math.sin(a), 0.0))
                row.append(place @ (direction * r + slip + Vector((0, 0, z + level + chip))))
                uv.append((shift + i / sides, (z + level) / metres))
                out.append(place.to_3x3() @ direction)
            rows.append(row)
            uvs.append(uv)
            normals.append(out)
        model.grid(rows, uvs, normals)
        if z + drum >= high - 0.05 or lying is not None:
            for row, flip in ((rows[-1], False), (rows[0], True)) if lying is not None else ((rows[-1], False),):
                ring = row[:-1]
                corners = list(reversed(ring)) if flip else ring
                turned = [
                    (0.5 + 0.15 * math.cos(math.tau * i / sides), 0.5 + 0.15 * math.sin(math.tau * i / sides))
                    for i in range(sides)
                ]
                model.face([model.point(p) for p in corners], turned, smooth=False)
        z += drum


# ------------------------------------------------------------------------------------------------- the lantern
def lantern() -> Model:
    """A wooden post with an arm, from which a lit lantern hangs over the road."""
    model = Model()
    wood_low, wood_high = nature_textures.LANTERN_WOOD

    def box(low: Sequence[float], high: Sequence[float], plain: tuple[float, float] | None = None, top: float = 1.0) -> None:
        middle = [(a + b) / 2 for a, b in zip(low, high, strict=True)]
        points = [
            Vector((middle[0] + (x - middle[0]) * by, middle[1] + (y - middle[1]) * by, z))
            for z, by in ((low[2], 1.0), (high[2], top))
            for x, y in ((low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1]))
        ]
        long = max(range(3), key=lambda axis: high[axis] - low[axis])

        def uv(point: Vector, normal: Vector) -> tuple[float, float]:
            if plain is not None:
                return plain
            across = [axis for axis in range(3) if axis != long and abs(normal[axis]) < 0.7] or [(long + 1) % 3]
            side = (point[across[0]] - low[across[0]]) / (high[across[0]] - low[across[0]])
            return wood_low + (wood_high - wood_low) * (0.2 + 0.4 * side), point[long] / 1.5

        model.solid(points, BOX_FACES, uv)

    iron, glass = nature_textures.LANTERN_IRON, nature_textures.LANTERN_GLASS
    box((-0.09, -0.09, -0.6), (0.09, 0.09, 2.75), top=0.85)
    box((-0.055, -0.80, 2.42), (0.055, 0.20, 2.53))
    box((-0.05, -0.05, 2.75), (0.05, 0.05, 2.84), iron, top=0.3)
    box((-0.012, -0.692, 2.28), (0.012, -0.668, 2.42), iron)
    box((-0.15, -0.83, 2.16), (0.15, -0.53, 2.28), iron, top=0.25)
    box((-0.10, -0.78, 1.86), (0.10, -0.58, 2.16), glass, top=1.15)
    box((-0.125, -0.805, 1.81), (0.125, -0.555, 1.86), iron)
    for x, y in itertools.product((-0.11, 0.11), (-0.79, -0.57)):
        box((x - 0.012, y - 0.012, 1.86), (x + 0.012, y + 0.012, 2.16), iron)
    return model


PIECES: dict[str, tuple[Callable[[], Model], Callable[[], town_textures.Image], float, bool]] = {
    "Pine": (pine, nature_textures.pine, 0.85, True),
    "GrassPatch": (grass, nature_textures.grass, 0.8, True),
    "Boulders": (boulders, nature_textures.rock, 0.88, False),
    "RockSpires": (spires, nature_textures.rock, 0.88, False),
    "TempleRuin": (ruin, nature_textures.ruin, 0.86, False),
    "RoadLantern": (lantern, nature_textures.lantern, 0.6, False),
}


def write_glb(path: Path) -> None:
    """Writes everything in the scene."""
    out = path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_image_format="AUTO",
        export_animations=False,
        export_skins=False,
        export_morph=False,
    )
    print(f"WROTE {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main(arguments: Sequence[str]) -> None:
    if not arguments:
        raise SystemExit("usage: nature_kit.py -- <out.glb> [<preview folder>]")
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    materials: dict[str, bpy.types.Material] = {}
    made: list[bpy.types.Object] = []
    for name, (build, paint, roughness, cut_out) in PIECES.items():
        if paint.__name__ not in materials:
            materials[paint.__name__] = make_material(paint.__name__, paint(), roughness=roughness, cut_out=cut_out)
        piece = build().object(name, materials[paint.__name__])
        size = [round(v, 2) for v in piece.dimensions]
        triangles = sum(len(f.vertices) - 2 for f in piece.data.polygons)
        print(f"PIECE {name}: {size} m, {triangles} triangles, {len(piece.data.vertices)} points")
        made.append(piece)
    if len(arguments) > 1:
        import preview

        preview.pictures(made, Path(arguments[1]))
    write_glb(Path(arguments[0]))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
