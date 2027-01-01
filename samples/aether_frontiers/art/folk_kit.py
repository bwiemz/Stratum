"""Builds the people of Aether Frontiers in Blender and writes them as one `.glb`, one object per kind of person.

    blender --background --factory-startup --python-exit-code 3 --python folk_kit.py -- <out.glb> [<preview folder>]

Needs BlenderAgent (https://github.com/bwiemz/Ai_assisted_blender) for `agent.texgraph`. `cook_kit.sh` runs this and cooks
the result; `../src/main.cpp` gives the models to the townspeople and raiders.

They are figures in one pose, without a skeleton. All share one picture, so that a whole town needs only one texture. The
origin is 0.9 m above the soles, in the middle of the capsule that stands for a person in the game; only the captain, whom
the game places by the feet, has it at the soles. They look along -Y.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]  # only exists inside Blender
import numpy as np
from mathutils import Vector  # pyright: ignore[reportMissingImports]  # only exists inside Blender

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import nature_textures
import town_textures
from nature_kit import make_material, write_glb
from nature_textures import Canvas
from shapes import Figure
from town_textures import Image

ORIGIN = 0.9
CELLS = 4  # the picture has 4 x 4 fields
# What is in which field, from the bottom left
FIELDS = (
    *("face", "skin", "hair", "straw"),
    *("linen", "green", "red", "blue"),
    *("brown", "leather", "boots", "iron"),
    *("wood", "ochre", "grey", "black"),
)
CLOTH = {
    "linen": (0.66, 0.60, 0.48),
    "green": (0.22, 0.32, 0.17),
    "red": (0.47, 0.13, 0.10),
    "blue": (0.16, 0.25, 0.42),
    "brown": (0.34, 0.24, 0.16),
    "ochre": (0.60, 0.42, 0.17),
    "grey": (0.36, 0.35, 0.34),
    "black": (0.13, 0.12, 0.13),
}
SKIN = (0.71, 0.51, 0.39)


# ------------------------------------------------------------------------------------------------ picture
def _cloth(size: int, colour: Sequence[float], seed: int) -> Image:
    """Woven cloth with soft folds that fall downwards."""
    draw = np.random.default_rng(seed)
    v, u = np.mgrid[0:size, 0:size] / size
    folds = np.zeros((size, size))
    for k in (3, 5, 8):
        strength, start, sway = draw.uniform(0.4, 1.0), draw.uniform(), draw.uniform()
        folds += strength * np.sin(math.tau * (k * u + start + 0.06 * np.sin(math.tau * (v + sway))))
    weave = np.sin(math.tau * u * size / 4) * np.sin(math.tau * v * size / 4)
    light = 1.0 + 0.10 * folds + 0.06 * weave + draw.normal(0.0, 0.03, (size, size))
    return np.clip(np.asarray(colour)[None, None, :] * light[..., None], 0.0, 1.0)


def _strands(size: int, dark: Sequence[float], light: Sequence[float], seed: int) -> Image:
    """Hair or straw: many strokes along V."""
    draw = np.random.default_rng(seed)
    canvas = Canvas(size, size, dark)
    canvas.rgb[...] = np.asarray(dark)
    for _ in range(size * 3):
        x, y, t = draw.uniform(0, size), draw.uniform(-0.3 * size, size), draw.uniform()
        colour = [a + (b - a) * t for a, b in zip(dark, light, strict=True)]
        canvas.stroke((x, y), (x + draw.uniform(-4, 4), y + draw.uniform(0.2, 0.5) * size), 2.2, 1.0, colour)
    return canvas.rgb


def _face(size: int) -> Image:
    """The front of a head: eyes, brows, mouth, and warmer cheeks. U runs across the face and V upwards."""
    canvas = Canvas(size, size, SKIN)
    v, u = np.mgrid[0:size, 0:size] / size
    left, right = (np.exp(-(((u - x) / 0.10) ** 2 + ((v - 0.40) / 0.09) ** 2)) for x in (0.31, 0.69))
    warm = left + right
    canvas.rgb[...] = np.asarray(SKIN)[None, None, :] * (1.0 - warm[..., None] * np.array((0.0, 0.13, 0.13)))

    def line(a: tuple[float, float], b: tuple[float, float], wide: float, tip: float, colour: Sequence[float]) -> None:
        canvas.stroke((a[0] * size, a[1] * size), (b[0] * size, b[1] * size), wide * size, tip * size, colour)

    for side in (-1.0, 1.0):
        x = 0.5 + side * 0.15
        line((x - 0.055, 0.535), (x + 0.055, 0.535), 0.050, 0.050, (0.47, 0.31, 0.24))  # the socket
        line((x - 0.040, 0.530), (x + 0.040, 0.530), 0.032, 0.032, (0.86, 0.83, 0.78))
        line((x - 0.008, 0.530), (x + 0.008, 0.530), 0.036, 0.036, (0.12, 0.09, 0.07))
        line((x - side * 0.060, 0.610), (x + side * 0.065, 0.600), 0.030, 0.012, (0.20, 0.13, 0.08))
    line((0.425, 0.262), (0.5, 0.255), 0.014, 0.024, (0.47, 0.20, 0.17))
    line((0.5, 0.255), (0.575, 0.262), 0.024, 0.014, (0.47, 0.20, 0.17))
    return canvas.rgb


def picture(size: int = 1024) -> Image:
    atlas = np.ones((size, size, 4), dtype=np.float32)
    field = size // CELLS
    wood = town_textures.draw("beam")["albedo"][..., :3]
    step = wood.shape[0] // field
    grain = np.random.default_rng(140).normal(1.0, 0.035, (field, field, 1))
    for index, name in enumerate(FIELDS):
        if name == "face":
            pixels = _face(field)
        elif name == "skin":
            pixels = np.asarray(SKIN) * grain
        elif name == "hair":
            pixels = _strands(field, (0.12, 0.075, 0.045), (0.34, 0.22, 0.13), 141)
        elif name == "straw":
            pixels = _strands(field, (0.45, 0.34, 0.15), (0.78, 0.65, 0.36), 142)
        elif name == "wood":
            pixels = np.transpose(wood[::step, ::step], (1, 0, 2))
        elif name == "leather":
            pixels = np.asarray((0.27, 0.165, 0.10)) * grain
        elif name == "boots":
            pixels = np.asarray((0.145, 0.10, 0.07)) * grain
        elif name == "iron":
            pixels = np.asarray((0.40, 0.41, 0.43)) * grain
        else:
            pixels = _cloth(field, CLOTH[name], 150 + index)
        row, column = divmod(index, CELLS)
        atlas[row * field : (row + 1) * field, column * field : (column + 1) * field, :3] = np.clip(pixels, 0.0, 1.0)
    return atlas


# ------------------------------------------------------------------------------------------------- people
class Person(Figure):
    fields = FIELDS
    across = CELLS


_place = Person.place


def _at(x: float, y: float, z: float) -> Vector:
    return Vector((x, y, z - ORIGIN))


def _head(person: Person, *, hair: bool = True, beard: bool = False) -> None:
    def face(u: float, v: float) -> tuple[float, float]:
        # The front half of the head, which is in the middle of U, carries the face; the rest is plain skin
        across = (u if u < 0.5 else u - 1.0) * 2.0 + 0.5
        return _place("face", min(1.0, max(0.0, across)), v)

    person.limb([(_at(0, 0.005, 1.42), 0.058), (_at(0, -0.005, 1.54), 0.052)], "skin")
    person.ball(_at(0, -0.01, 1.625), Vector((0.082, 0.100, 0.122)), face, sides=14, rows=8)
    person.ball(_at(0, -0.112, 1.612), Vector((0.014, 0.022, 0.024)), "skin", sides=6, rows=4)  # the nose
    for side in (-1, 1):
        person.ball(_at(side * 0.083, 0.0, 1.618), Vector((0.012, 0.022, 0.032)), "skin", sides=6, rows=4)
    if hair:
        person.ball(_at(0, 0.018, 1.650), Vector((0.092, 0.104, 0.112)), "hair", sides=12, rows=5, low=-0.35)
    if beard:
        person.ball(_at(0, -0.060, 1.540), Vector((0.058, 0.056, 0.060)), "hair", sides=10, rows=5)


def _legs(person: Person, field: str) -> None:
    for side in (-1, 1):
        x = side * 0.095
        person.limb(
            [(_at(x, 0.01, 0.88), 0.092), (_at(x * 1.1, 0.0, 0.50), 0.066), (_at(x * 1.15, 0.01, 0.20), 0.055)], field
        )
        person.limb(
            [(_at(x * 1.12, 0.0, 0.36), 0.074), (_at(x * 1.15, 0.01, 0.12), 0.058), (_at(x * 1.15, 0.01, 0.0), 0.062)],
            "boots",
        )
        person.ball(_at(x * 1.25, -0.065, 0.045), Vector((0.052, 0.125, 0.052)), "boots", sides=10, rows=4, low=-0.85)


def _arm(person: Person, side: int, elbow: Vector, hand: Vector, field: str) -> None:
    shoulder = _at(side * 0.185, 0.005, 1.395)
    person.ball(shoulder, Vector((0.074, 0.070, 0.070)), field, sides=10, rows=5)
    wrist = hand + (elbow - hand) * 0.18
    person.limb([(shoulder, 0.062), (elbow, 0.050), (wrist, 0.046)], field)
    person.limb([(wrist, 0.032), (hand, 0.030)], "skin", sides=6)
    person.ball(hand, Vector((0.040, 0.042, 0.050)), "skin", sides=8, rows=4)


def _torso(person: Person, field: str, hem: float, flare: float) -> None:
    person.stack(
        [
            (_at(0, 0.0, hem), 0.185 * flare, 0.155 * flare),
            (_at(0, 0.0, (hem + 1.0) / 2), 0.180 * (1 + flare) / 2, 0.140 * (1 + flare) / 2),
            (_at(0, 0.0, 1.00), 0.158, 0.118),
            (_at(0, 0.0, 1.20), 0.178, 0.128),
            (_at(0, 0.0, 1.36), 0.196, 0.122),
            (_at(0, 0.0, 1.435), 0.130, 0.092),
            (_at(0, 0.0, 1.465), 0.062, 0.060),
        ],
        field,
        14,
        inside=True,
    )


def _belt(person: Person, field: str = "leather") -> None:
    person.stack([(_at(0, 0, 0.965), 0.172, 0.132), (_at(0, 0, 1.025), 0.166, 0.127)], field, 14)
    person.bar(_at(0, -0.136, 0.965), _at(0, -0.131, 1.025), 0.055, 0.02, "iron")


def farmer() -> Person:
    """Green tunic, straw hat, and a hay fork in the right hand."""
    person = Person()
    _legs(person, "brown")
    _torso(person, "green", 0.66, 1.22)
    _belt(person)
    _head(person, beard=True)
    fork = _at(-0.40, -0.16, 0.0)
    _arm(person, -1, _at(-0.33, 0.02, 1.16), _at(-0.40, -0.16, 1.14), "linen")
    _arm(person, 1, _at(0.265, 0.045, 1.14), _at(0.275, -0.03, 0.88), "linen")
    person.limb([(fork, 0.016), (fork + Vector((0, 0, 1.62)), 0.014)], "wood", 6)
    for x in (-0.07, 0.0, 0.07):
        person.limb(
            [
                (fork + Vector((x * 0.5, 0, 1.58)), 0.010),
                (fork + Vector((x, 0, 1.68)), 0.009),
                (fork + Vector((x, -0.02, 1.88)), 0.004),
            ],
            "iron",
            5,
        )
    person.bar(fork + Vector((-0.07, 0, 1.63)), fork + Vector((0.07, 0, 1.63)), 0.018, 0.018, "iron")
    # The brim hangs a little
    person.stack([(_at(0, 0.0, 1.672), 0.235, 0.240), (_at(0, 0.0, 1.700), 0.108, 0.120)], "straw", 16, inside=True)
    person.ball(_at(0, 0.0, 1.695), Vector((0.108, 0.120, 0.105)), "straw", sides=14, rows=4, low=0.0)
    return person


def townswoman() -> Person:
    """A long blue dress with an apron and a headscarf, and a basket on the arm."""
    person = Person()
    person.ball(_at(-0.07, -0.13, 0.03), Vector((0.045, 0.085, 0.035)), "boots", sides=8, rows=4)
    person.ball(_at(0.07, -0.13, 0.03), Vector((0.045, 0.085, 0.035)), "boots", sides=8, rows=4)
    person.stack(
        [
            (_at(0, 0.02, 0.02), 0.300, 0.270),
            (_at(0, 0.01, 0.35), 0.245, 0.215),
            (_at(0, 0.0, 0.78), 0.190, 0.155),
            (_at(0, 0.0, 1.03), 0.138, 0.108),
            (_at(0, -0.005, 1.20), 0.166, 0.132),
            (_at(0, -0.005, 1.35), 0.178, 0.120),
            (_at(0, 0.0, 1.430), 0.120, 0.088),
            (_at(0, 0.0, 1.462), 0.060, 0.058),
        ],
        "blue",
        16,
        inside=True,
    )
    # The apron lies on the front of the dress
    profile = ((0.20, 0.279, 0.253), (0.45, 0.240, 0.215), (0.78, 0.200, 0.168), (1.03, 0.147, 0.119))
    turns = [math.radians(-90 + d) for d in (-48, -24, 0, 24, 48)]
    person.grid(
        [[_at(math.cos(a) * wide, math.sin(a) * deep, z) for a in turns] for z, wide, deep in profile],
        [[_place("linen", i / 4, k / 3) for i in range(5)] for k in range(4)],
        [[Vector((math.cos(a), math.sin(a), 0.18)) for a in turns] for _ in profile],
    )
    person.stack([(_at(0, 0, 1.005), 0.149, 0.120), (_at(0, 0, 1.050), 0.146, 0.117)], "linen", 14)
    _head(person, hair=False)
    person.ball(_at(0, 0.020, 1.645), Vector((0.098, 0.108, 0.120)), "ochre", sides=12, rows=6, low=-0.55)
    person.limb([(_at(0, 0.11, 1.60), 0.050), (_at(0, 0.135, 1.50), 0.040), (_at(0, 0.125, 1.40), 0.016)], "ochre", 8)
    _arm(person, -1, _at(-0.262, 0.045, 1.15), _at(-0.200, -0.150, 1.06), "blue")
    _arm(person, 1, _at(0.262, 0.030, 1.14), _at(0.265, -0.060, 0.90), "blue")
    basket = Vector((-0.27, -0.13, 0.0))
    person.stack(
        [(_at(0, 0, 0.82) + basket, 0.085, 0.120), (_at(0, 0, 0.96) + basket, 0.115, 0.160)], "straw", 12, inside=True
    )
    person.ball(_at(0, 0, 0.935) + basket, Vector((0.105, 0.148, 0.045)), "linen", sides=10, rows=3, low=0.0)
    hoop = [math.pi * k / 6 for k in range(7)]
    person.limb([(_at(0, -0.155 * math.cos(a), 0.95 + 0.15 * math.sin(a)) + basket, 0.010) for a in hoop], "straw", 5)
    return person


def _fighter(tunic: str, sleeves: str, trousers: str) -> Person:
    person = Person()
    _legs(person, trousers)
    _torso(person, tunic, 0.60, 1.25)
    _belt(person)
    for side in (-1, 1):  # shoulder pieces
        person.ball(_at(side * 0.190, 0.005, 1.400), Vector((0.090, 0.086, 0.074)), "leather", sides=10, rows=4, low=0.0)
    _arm(person, 1, _at(0.275, 0.040, 1.14), _at(0.262, -0.070, 0.90), sleeves)
    return person


def guard() -> Person:
    """A blue tunic with a white stripe, a kettle hat, a spear and a round shield."""
    person = _fighter("blue", "grey", "grey")
    person.bar(_at(0, -0.136, 1.05), _at(0, -0.131, 1.33), 0.11, 0.012, "linen")
    _head(person, hair=False, beard=True)
    person.stack([(_at(0, 0.0, 1.665), 0.165, 0.175), (_at(0, 0.0, 1.700), 0.103, 0.118)], "iron", 16, inside=True)
    person.ball(_at(0, 0.0, 1.698), Vector((0.103, 0.118, 0.100)), "iron", sides=14, rows=4, low=0.0)
    _arm(person, -1, _at(-0.330, 0.020, 1.17), _at(-0.400, -0.160, 1.20), "grey")
    foot = _at(-0.40, -0.16, 0.0)
    person.limb([(foot, 0.016), (foot + Vector((0, 0, 2.05)), 0.014)], "wood", 6)
    person.limb(
        [(foot + Vector((0, 0, 2.03)), 0.020), (foot + Vector((0, 0, 2.10)), 0.030), (foot + Vector((0, 0, 2.30)), 0.003)],
        "iron",
        4,
    )
    _shield(person, "blue")
    return person


def raider() -> Person:
    """Black and red, a hood, an axe and a round shield."""
    person = _fighter("black", "red", "brown")
    person.bar(_at(-0.13, -0.120, 1.38), _at(0.12, -0.136, 1.03), 0.05, 0.016, "leather")
    _head(person, hair=True, beard=True)
    person.ball(_at(0, 0.028, 1.645), Vector((0.108, 0.120, 0.135)), "red", sides=12, rows=6, low=-0.75)
    person.stack(
        [(_at(0, 0.01, 1.36), 0.215, 0.160), (_at(0, 0.01, 1.455), 0.135, 0.115), (_at(0, 0.02, 1.535), 0.085, 0.085)],
        "red",
        14,
    )
    _arm(person, -1, _at(-0.300, 0.030, 1.15), _at(-0.330, -0.190, 1.02), "red")
    grip = _at(-0.33, -0.19, 1.02)
    down, up = grip + Vector((0, 0.12, -0.20)), grip + Vector((0, -0.25, 0.42))
    person.limb([(down, 0.016), (up, 0.014)], "wood", 6)
    along = (up - down).normalized()
    edge = Vector((0.0, along.z, -along.y)) * -0.15
    head = up - along * 0.07
    person.bar(head, head + edge * 0.55, 0.030, 0.095, "iron")
    person.bar(head + edge * 0.50, head + edge, 0.012, 0.170, "iron")
    _shield(person, "red")
    return person


def captain() -> Person:
    """The leader of the raiders: black and ochre, an iron cap with a crest, a long cloak, a great axe."""
    person = _fighter("black", "grey", "black")
    _head(person, hair=True, beard=True)
    person.ball(_at(0, 0.005, 1.680), Vector((0.104, 0.118, 0.112)), "iron", sides=14, rows=4, low=0.0)
    person.stack([(_at(0, 0.005, 1.662), 0.108, 0.122), (_at(0, 0.005, 1.700), 0.106, 0.120)], "ochre", 14)
    person.bar(_at(0, -0.118, 1.700), _at(0, -0.122, 1.600), 0.022, 0.012, "iron")  # over the nose
    crest = [math.pi * k / 6 for k in range(7)]
    person.limb([(_at(0, 0.005 - 0.125 * math.cos(a), 1.70 + 0.125 * math.sin(a)), 0.020) for a in crest], "red", 6)
    # The cloak hangs from the shoulders and reaches around the back
    profile = ((0.16, 0.36, 0.30), (0.60, 0.31, 0.25), (1.10, 0.265, 0.19), (1.38, 0.245, 0.15), (1.47, 0.110, 0.095))
    turns = [math.radians(d) for d in range(-12, 193, 17)]
    last = len(turns) - 1
    person.grid(
        [[_at(math.cos(a) * wide, math.sin(a) * deep, z) for a in turns] for z, wide, deep in profile],
        [[_place("ochre", i / last, k / 4) for i in range(last + 1)] for k in range(5)],
        [[Vector((math.cos(a), math.sin(a), 0.12)) for a in turns] for _ in profile],
        both_sides=True,
    )
    _arm(person, -1, _at(-0.330, 0.020, 1.17), _at(-0.400, -0.160, 1.20), "grey")
    foot = _at(-0.40, -0.16, 0.0)
    person.limb([(foot, 0.018), (foot + Vector((0, 0, 1.72)), 0.016)], "wood", 6)
    head = foot + Vector((0, 0, 1.55))
    for way in (-1, 1):
        person.bar(head, head + Vector((0, way * 0.09, 0)), 0.034, 0.10, "iron")
        person.bar(head + Vector((0, way * 0.08, 0)), head + Vector((0, way * 0.19, 0)), 0.014, 0.25, "iron")
    for point in person.points:
        point.z += ORIGIN
    return person


def _shield(person: Person, field: str) -> None:
    """A round shield on the left forearm that faces outwards."""
    middle, out = _at(0.335, -0.055, 1.00), Vector((0.96, -0.28, 0.0)).normalized()
    side, up = Vector((-out.y, out.x, 0.0)), Vector((0.0, 0.0, 1.0))
    turns = [math.tau * i / 16 for i in range(17)]
    ring = [side * math.cos(a) + up * math.sin(a) for a in turns]

    def row(radius: float, ahead: float) -> list[Vector]:
        return [middle + d * radius + out * ahead for d in ring]

    def spots(name: str, radius: float) -> list[tuple[float, float]]:
        return [_place(name, 0.5 + 0.5 * radius * math.cos(a), 0.5 + 0.5 * radius * math.sin(a)) for a in turns]

    soft = [(out + d * 0.25).normalized() for d in ring]
    person.grid([row(0.275, 0.0), row(0.060, 0.045)], [spots(field, 1.0), spots(field, 0.2)], [soft, soft])
    person.grid(
        [row(0.275, 0.0)[::-1], row(0.010, 0.030)[::-1]], [spots("wood", 1.0), spots("wood", 0.05)], [[-out] * 17] * 2
    )
    person.grid([row(0.295, 0.0), row(0.295, 0.022), row(0.262, 0.022)], [spots("iron", 1.0)] * 3, [ring, soft, soft])
    boss = [(0.072, 0.040), (0.055, 0.075), (0.025, 0.092), (0.001, 0.095)]
    domes = [[(out * (0.25 + 0.25 * k) + d * (0.9 - 0.3 * k)).normalized() for d in ring] for k in range(4)]
    person.grid([row(r, h) for r, h in boss], [spots("iron", 0.3)] * 4, domes)


PIECES: dict[str, Callable[[], Person]] = {
    "Captain": captain,
    "Farmer": farmer,
    "Guard": guard,
    "Raider": raider,
    "Townswoman": townswoman,
}


def main(arguments: Sequence[str]) -> None:
    if not arguments:
        raise SystemExit("usage: folk_kit.py -- <out.glb> [<preview folder>]")
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    material = make_material("folk", nature_textures.opaque(picture()[..., :3]), roughness=0.85, cut_out=False)
    made = []
    for name, build in PIECES.items():
        person = build().object(name, material)
        made.append(person)
        triangles = sum(len(p.vertices) - 2 for p in person.data.polygons)
        low, high = (f(v.co.z for v in person.data.vertices) for f in (min, max))
        print(f"PIECE {name}: {triangles} triangles, from {low:.2f} to {high:.2f} m")
    if len(arguments) > 1:
        import preview

        for person in made:
            person.location.z = -min(v.co.z for v in person.data.vertices)  # on the floor
        bpy.context.view_layer.update()
        preview.pictures(made, Path(arguments[1]), width=480, height=760, towards=(-0.35, -1.0, 0.25))
        for person in made:
            person.location.z = 0.0
    write_glb(Path(arguments[0]))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
