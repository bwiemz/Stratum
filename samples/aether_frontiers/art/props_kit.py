"""Builds single props of Aether Frontiers in Blender and writes them as one `.glb`, one object per prop.

    blender --background --factory-startup --python-exit-code 3 --python props_kit.py -- <out.glb> [<preview folder>]

Needs BlenderAgent (https://github.com/bwiemz/Ai_assisted_blender) for the textures. `cook_kit.sh` runs this and cooks the
result; `../src/main.cpp` places the props. All share one picture.

The barricade, its splinters and the crystal have their origin in the middle, because the game breaks the first and turns
towards the last;
the plinth and the obelisk stand on theirs.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]  # only exists inside Blender
import numpy as np
from mathutils import Matrix, Vector  # pyright: ignore[reportMissingImports]  # only exists inside Blender

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import town_textures
from nature_kit import make_material, write_glb
from shapes import Figure
from town_textures import Image

BARRICADE = (7.0, 1.4, 2.8)  # length, depth and height; `main.cpp` breaks a block of this size


class Prop(Figure):
    fields = ("wood", "stone", "crystal", "ochre")
    across = 2

    def block(
        self, low: float, high: float, wide_low: float, wide_high: float, sides: int, field: str, turn: float = 0.0
    ) -> None:
        """An upright block with flat sides that gets narrower from `low` to `high`, and its top."""
        corner = [turn + math.tau * i / sides for i in range(sides)]
        rings = [
            [Vector((math.cos(a) * r, math.sin(a) * r, z)) for a in corner] for z, r in ((low, wide_low), (high, wide_high))
        ]
        across = min(1.0, 2.0 * wide_low * math.sin(math.pi / sides) / STONE_METRES)
        up = min(1.0, (high - low) / STONE_METRES)
        for i in range(sides):
            j = (i + 1) % sides
            left, foot = (i * 0.37) % (1.001 - across), (low * 0.61 + i * 0.23) % (1.001 - up)
            spots = [(left, foot), (left + across, foot), (left + across, foot + up), (left, foot + up)]
            self.solid_face([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], [self.place(field, *s) for s in spots])
        reach = min(1.0, 2.0 * wide_high / STONE_METRES) / 2
        flat = [self.place(field, 0.5 + math.cos(a) * reach, 0.5 + math.sin(a) * reach) for a in corner]
        self.solid_face(rings[1], flat)

    def solid_face(self, corners: Sequence[Vector], spots: Sequence[tuple[float, float]]) -> None:
        self.face([self.point(p) for p in corners], spots, smooth=False)


STONE_METRES = 2.0  # how much stone one field shows


def picture(size: int = 1024) -> Image:
    half = size // 2
    atlas = np.ones((size, size, 4), dtype=np.float32)
    wood = town_textures.draw("beam")["albedo"][..., :3]
    wood = np.transpose(wood[:: wood.shape[0] // half, :: wood.shape[1] // half], (1, 0, 2))  # the grain along V
    atlas[:half, :half, :3] = np.clip(wood * 1.35, 0.0, 1.0)
    stone = town_textures.draw("cut_stone")["albedo"][..., :3]
    atlas[:half, half:, :3] = stone[:: stone.shape[0] // half, :: stone.shape[1] // half]
    v = np.linspace(0.0, 1.0, half)[:, None, None]
    atlas[half:, :half, :3] = np.array((0.45, 0.80, 0.92)) * (1 - v) + np.array((0.85, 1.0, 1.0)) * v
    atlas[half:, half:, :3] = np.array((0.62, 0.42, 0.16))
    return atlas


def barricade() -> Prop:
    """Sharpened trunks side by side, held by two beams, with props behind and pointed stakes in front."""
    draw, prop = random.Random(41), Prop()
    long, deep, high = BARRICADE
    floor, count = -high / 2, 17
    pitch = (long - 0.36) / (count - 1)
    for i in range(count):
        radius = draw.uniform(0.175, 0.205)
        x = -long / 2 + 0.18 + pitch * i
        top = high / 2 - draw.uniform(0.0, 0.45)
        lean = draw.uniform(-0.03, 0.03)
        foot = Vector((x, 0.0, floor - 0.25))
        shoulder = Vector((x + lean, 0.0, top - 0.42))
        prop.limb([(foot, radius), (shoulder, radius * 0.94), (Vector((x + lean, 0.0, top)), 0.012)], "wood", 8)
    for z in (floor + 0.75, floor + 1.75):
        for y in (-0.235, 0.235):
            prop.limb([(Vector((-long / 2, y, z)), 0.085), (Vector((long / 2, y, z + 0.05)), 0.075)], "wood", 7)
    for x in (-2.6, 0.0, 2.6):  # props on the town's side
        prop.limb([(Vector((x, deep / 2 + 0.02, floor - 0.1)), 0.085), (Vector((x, 0.24, floor + 1.72)), 0.075)], "wood", 7)
    for k in range(8):  # stakes against attackers
        x = -long / 2 + 0.5 + k * (long - 1.0) / 7
        tip = Vector((x + draw.uniform(-0.1, 0.1), -deep / 2, floor + draw.uniform(0.95, 1.25)))
        start = Vector((x, -0.12, floor - 0.1))
        prop.limb([(start, 0.065), (start + (tip - start) * 0.78, 0.055), (tip, 0.008)], "wood", 6)
    return prop


def splinters() -> Prop:
    """What the barricade breaks into: a bundle of broken trunks that fills a cube of one metre around the origin. The game
    stretches it to the size of each piece."""
    draw, prop = random.Random(44), Prop()
    for y in (-0.36, 0.0, 0.36):
        for i in range(4):
            x = -0.375 + 0.25 * i
            middle = Vector((x, y, draw.uniform(-0.1, 0.1)))
            for up in (1.0, -1.0):  # each half is closed at its end
                reach = draw.uniform(0.40, 0.48)
                shoulder = Vector((x + draw.uniform(-0.015, 0.015), y, up * (reach - 0.10)))
                tip = Vector((x + draw.uniform(-0.05, 0.05), y + draw.uniform(-0.05, 0.05), up * reach))
                prop.limb([(middle, 0.135), (shoulder, 0.13), (tip, 0.045)], "wood", 7)
    return prop


def crystal() -> Prop:
    """A group of six-sided crystals, 2.2 m high, whose middle is at the origin."""
    draw, prop = random.Random(42), Prop()
    shapes = [(0.0, 0.0, 2.2, 0.30)]
    for i in range(6):
        angle = math.tau * i / 6 + draw.uniform(-0.25, 0.25)
        shapes.append((angle, math.radians(draw.uniform(14, 30)), draw.uniform(0.85, 1.45), draw.uniform(0.13, 0.20)))
    for angle, lean, long, radius in shapes:
        out = Vector((math.cos(angle), math.sin(angle), 0.0))
        place = Matrix.Translation(Vector((0, 0, -1.1)) + out * (0.20 if lean else 0.0)) @ Matrix.Rotation(
            lean, 4, Vector((-out.y, out.x, 0.0))
        )
        start = draw.uniform(0.0, 1.0)
        rings = [
            [place @ Vector((math.cos(a) * r, math.sin(a) * r, z)) for a in (start + math.tau * k / 6 for k in range(6))]
            for z, r in ((0.0, radius * 0.72), (long * 0.72, radius))
        ]
        tip = place @ Vector((radius * 0.15, 0.0, long))
        for k in range(6):
            j = (k + 1) % 6
            tone = 0.15 + 0.7 * draw.random()
            spots = [prop.place("crystal", tone, 0.05), prop.place("crystal", tone, 0.05), prop.place("crystal", tone, 0.75)]
            prop.solid_face([rings[0][k], rings[0][j], rings[1][j], rings[1][k]], [*spots, spots[-1]])
            prop.solid_face([rings[1][k], rings[1][j], tip], [spots[-1], spots[-1], prop.place("crystal", tone, 0.98)])
    return prop


def plinth() -> Prop:
    """Three eight-sided steps, 0.6 m high, for the crystal."""
    prop = Prop()
    for k, wide in enumerate((1.9, 1.45, 1.0)):
        low = -0.4 if k == 0 else 0.2 * k
        prop.block(low, 0.2 * (k + 1), wide + 0.02, wide, 8, "stone", math.pi / 8)
    return prop


def obelisk() -> Prop:
    """A pointed pillar of five stones on a step, with an ochre band, 5.1 m high."""
    draw, prop = random.Random(43), Prop()
    turn = math.pi / 4
    prop.block(-0.4, 0.30, 1.15, 1.12, 4, "stone", turn)
    prop.block(0.30, 0.62, 0.86, 0.82, 4, "stone", turn)
    z, wide = 0.62, 0.66
    for k in range(5):
        high = z + (0.82 if k < 4 else 0.60)
        narrow = wide - 0.050
        prop.block(z, high - 0.03, wide, narrow, 4, "ochre" if k == 2 else "stone", turn + draw.uniform(-0.02, 0.02))
        prop.block(high - 0.03, high, narrow - 0.03, narrow - 0.03, 4, "stone", turn)  # the joint
        z, wide = high, narrow
    prop.block(z, z + 0.60, wide, 0.02, 4, "stone", turn)
    return prop


PIECES: dict[str, Callable[[], Prop]] = {
    "Barricade": barricade,
    "Crystal": crystal,
    "Obelisk": obelisk,
    "Plinth": plinth,
    "Splinters": splinters,
}


def main(arguments: Sequence[str]) -> None:
    if not arguments:
        raise SystemExit("usage: props_kit.py -- <out.glb> [<preview folder>]")
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    material = make_material("props", picture(), roughness=0.85, cut_out=False)
    made = []
    for name, build in PIECES.items():
        prop = build().object(name, material)
        made.append(prop)
        triangles = sum(len(p.vertices) - 2 for p in prop.data.polygons)
        low, high = (Vector(f(v.co[i] for v in prop.data.vertices) for i in range(3)) for f in (min, max))
        print(f"PIECE {name}: {triangles} triangles, from {[round(c, 2) for c in low]} to {[round(c, 2) for c in high]} m")
    if len(arguments) > 1:
        import preview

        for prop in made:
            prop.location.z = -min(v.co.z for v in prop.data.vertices)  # on the floor
        bpy.context.view_layer.update()
        preview.pictures(made, Path(arguments[1]), towards=(-0.45, -1.0, 0.35))
        for prop in made:
            prop.location.z = 0.0
    write_glb(Path(arguments[0]))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
