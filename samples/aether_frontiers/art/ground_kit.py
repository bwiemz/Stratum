"""Builds four plates of ground in Blender, whose pictures the terrain of Aether Frontiers uses, and writes one `.glb`.

    blender --background --factory-startup --python-exit-code 3 --python ground_kit.py -- <out.glb> [<preview folder>]

Needs BlenderAgent (https://github.com/bwiemz/Ai_assisted_blender) for `agent.texgraph`. `cook_kit.sh` runs this and
cooks the result; the "ground" list of `../world/aether_frontiers.stpcg` names the pictures and how large a tile is.
Every picture is seamless. A plate shows one tile and can also be placed as a model.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]  # only exists inside Blender
import numpy as np
from agent import texgraph  # pyright: ignore[reportMissingImports]  # only exists inside Blender
from mathutils import Vector  # pyright: ignore[reportMissingImports]  # only exists inside Blender

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import nature_textures
import town_textures
from nature_kit import Model, make_material, write_glb
from nature_textures import Canvas
from town_textures import Image, Node

TILE_METRES = {"Meadow": 4.0, "Dirt": 4.0, "Rock": 6.0, "Snow": 6.0}


def even_out(pixels: Image, strength: float = 0.85) -> Image:
    """Takes the large light and dark patches out of a tile. On a plain of a hundred tiles the eye finds every one of them
    again and sees a grid, while blades and pebbles all look alike."""
    size = pixels.shape[0]
    frequency = np.fft.fftfreq(size)[:, None] ** 2 + np.fft.rfftfreq(size)[None, :] ** 2
    keep = np.exp(-2.0 * (np.pi * size * 0.06) ** 2 * frequency)  # a blur over 6 % of the tile that wraps around
    out = pixels.copy()
    for channel in range(3):
        flat = pixels[..., channel]
        broad = np.fft.irfft2(np.fft.rfft2(flat) * keep, s=flat.shape)
        out[..., channel] = flat * (flat.mean() / np.maximum(broad, 1e-3)) ** strength
    return np.clip(out, 0.0, 1.0)


def meadow(size: int = 1024) -> Image:
    """Short grass from above: thousands of blades over dark soil, in patches of fresh and dry green."""
    nodes: dict[str, Node] = {
        "broad": {"op": "noise", "scale": 3, "octaves": 5, "roughness": 0.55, "seed": 111},
        "basecolor": town_textures.ramp("broad", (0.10, 0.10, 0.055), (0.155, 0.17, 0.08), (0.20, 0.215, 0.10)),
        "dry": {"op": "noise", "scale": 2, "octaves": 5, "roughness": 0.6, "seed": 112},
    }
    graph = {"name": "meadow", "size": size, "nodes": nodes, "outputs": {"basecolor": "basecolor", "dry": "dry"}}
    maps = texgraph.evaluate(graph)
    dry = np.clip((maps["dry"] - 0.35) / 0.3, 0.0, 1.0)
    canvas = Canvas(size, size, (0.0, 0.0, 0.0), wrap=True)
    canvas.rgb[...] = maps["basecolor"][..., :3]
    draw = np.random.default_rng(113)
    dark, fresh, straw = np.array((0.15, 0.20, 0.075)), np.array((0.34, 0.43, 0.165)), np.array((0.53, 0.49, 0.26))
    for layer in np.linspace(0.0, 1.0, 15000):
        x, y = draw.uniform(0, size, 2)
        turn, long = draw.uniform(0, 2 * np.pi), draw.uniform(16.0, 34.0)
        here = float(dry[int(y) % size, int(x) % size])
        colour = dark + (fresh - dark) * (0.25 + 0.75 * layer) * draw.uniform(0.7, 1.1)
        colour = colour + (straw - colour) * here * draw.uniform(0.0, 0.75) * layer
        canvas.stroke((x, y), (x + np.cos(turn) * long, y + np.sin(turn) * long), 3.6, 1.2, colour)
    return nature_textures.opaque(canvas.rgb)


def dirt(size: int = 1024) -> Image:
    """Trodden earth with pebbles of several sizes."""
    nodes: dict[str, Node] = {
        "broad": {"op": "noise", "scale": 4, "octaves": 6, "roughness": 0.6, "seed": 121},
        "grain": {"op": "noise", "scale": 40, "octaves": 4, "roughness": 0.65, "seed": 122},
        "earth": {"op": "blend", "a": "broad", "b": "grain", "mode": "overlay", "opacity": 0.55},
        "stones_sharp": {"op": "cells", "kind": "F2F1", "scale": 34, "seed": 123},
        "stones_raw": {"op": "blur", "input": "stones_sharp", "radius": 0.0025},
        "stones": {"op": "levels", "input": "stones_raw", "in_low": 0.12, "in_high": 0.6},
        "some_raw": {"op": "cells", "kind": "ID", "scale": 34, "seed": 123},
        "some": {"op": "levels", "input": "some_raw", "in_low": 0.80, "in_high": 0.84},
        "none": {"op": "uniform", "value": [0.0]},
        "pebbles": {"op": "blend", "a": "none", "b": "stones", "mask": "some", "mode": "copy"},
        "pebble_mask": {"op": "levels", "input": "pebbles", "in_low": 0.08, "in_high": 0.2},
        "height": {"op": "blend", "a": "earth", "b": "pebbles", "mode": "screen", "opacity": 0.8},
        "ao": {"op": "height_to_ao", "input": "height", "depth": 0.03, "radius": 0.012},
        "tone": {"op": "levels", "input": "earth", "in_low": 0.25, "in_high": 0.75},
        "soil": town_textures.ramp("tone", (0.27, 0.205, 0.14), (0.40, 0.315, 0.225), (0.52, 0.425, 0.315)),
        "pebble_tone": {"op": "blend", "a": "some_raw", "b": "grain", "mode": "overlay", "opacity": 0.8},
        "pebble": town_textures.ramp("pebble_tone", (0.27, 0.235, 0.19), (0.43, 0.385, 0.32), (0.55, 0.505, 0.43)),
        "colour": {"op": "blend", "a": "soil", "b": "pebble", "mask": "pebble_mask", "opacity": 0.85},
        "basecolor": {"op": "blend", "a": "colour", "b": "ao", "mode": "multiply", "opacity": 0.8},
    }
    return nature_textures.opaque(nature_textures.tile("dirt", size, nodes))


def snow(size: int = 512) -> Image:
    nodes: dict[str, Node] = {
        "drift_raw": {"op": "noise", "scale": 3, "octaves": 5, "roughness": 0.5, "seed": 131},
        "drift": {"op": "transform", "input": "drift_raw", "tiling": [1.0, 3.0]},
        "grain": {"op": "noise", "scale": 50, "octaves": 3, "seed": 132},
        "tone": {"op": "blend", "a": "drift", "b": "grain", "mode": "overlay", "opacity": 0.3},
        "basecolor": town_textures.ramp("tone", (0.80, 0.85, 0.92), (0.91, 0.935, 0.965), (0.97, 0.98, 0.99)),
    }
    return nature_textures.opaque(nature_textures.tile("snow", size, nodes))


PIECES: dict[str, tuple[Callable[[], Image], float]] = {
    "Meadow": (meadow, 0.92),
    "Dirt": (dirt, 0.94),
    "Rock": (nature_textures.rock, 0.86),
    "Snow": (snow, 0.6),
}


def main(arguments: Sequence[str]) -> None:
    if not arguments:
        raise SystemExit("usage: ground_kit.py -- <out.glb> [<preview folder>]")
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    made: list[bpy.types.Object] = []
    for name, (paint, roughness) in PIECES.items():
        half = TILE_METRES[name] / 2
        plate = Model()
        rows = [[Vector((x, y, 0.0)) for x in (-half, half)] for y in (-half, half)]
        plate.grid(rows, [[(0.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, 1.0)]])
        pixels = even_out(paint())
        made.append(plate.object(name, make_material(f"ground_{name.lower()}", pixels, roughness=roughness, cut_out=False)))
        mean = [round(float(v), 2) for v in pixels[..., :3].mean((0, 1))]
        print(f"PIECE {name}: {TILE_METRES[name]} m, mean colour {mean}")
    if len(arguments) > 1:
        import preview

        preview.pictures(made, Path(arguments[1]), towards=(0.2, -0.5, 1.0))
    write_glb(Path(arguments[0]))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
