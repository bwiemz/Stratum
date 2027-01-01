"""The textures of the Aether Frontiers nature kit: needles and bark, grass, rock, and the roadside lantern.

The engine's foliage system draws each kind of plant with one mesh and one picture, and cuts out what has an alpha below
one half. So the pine keeps its branches and its bark in one picture, and the lantern its wood, iron and glass. Like in
`town_textures.py`, everything is computed and always comes out the same. Pictures are RGBA with the bottom row first.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from agent import texgraph  # pyright: ignore[reportMissingImports]  # only exists inside Blender

import town_textures
from town_textures import Image, Node

Colour = Sequence[float] | np.ndarray

PINE_CELLS = ((0.0, 0.375), (0.375, 0.75))  # where the two painted branches are, along U
PINE_BARK = (0.76, 0.99)  # the strip of bark, which repeats along V
GRASS_CELLS = ((0.0, 0.5), (0.5, 1.0))
LANTERN_WOOD = (0.01, 0.49)
LANTERN_IRON = (0.75, 0.25)  # the middle of each plain field
LANTERN_GLASS = (0.75, 0.75)
ROCK_METRES = 4.0  # one tile of rock in the world


class Canvas:
    """A picture on which tapering strokes are painted, later ones over earlier ones."""

    def __init__(self, width: int, height: int, under: Colour, *, wrap: bool = False) -> None:
        self.width, self.height, self.wrap = width, height, wrap
        self.rgb = np.ones((height, width, 3), dtype=np.float32) * np.asarray(under, dtype=np.float32)
        self.alpha = np.zeros((height, width), dtype=np.float32)

    def stroke(self, a: Sequence[float], b: Sequence[float], wide: float, tip: float, colour: Colour) -> None:
        """A line from `a` to `b` in pixels that is `wide` pixels thick at its start and `tip` at its end."""
        reach = max(wide, tip) / 2 + 1.5
        if self.wrap:  # what leaves one edge comes back at the other
            for axis, size in enumerate((self.width, self.height)):
                for over, back in ((min(a[axis], b[axis]) < reach, size), (max(a[axis], b[axis]) > size - reach, -size)):
                    if over:
                        shift = (back, 0) if axis == 0 else (0, back)
                        self._paint(
                            (a[0] + shift[0], a[1] + shift[1]), (b[0] + shift[0], b[1] + shift[1]), reach, wide, tip, colour
                        )
        self._paint(a, b, reach, wide, tip, colour)

    def _paint(self, a: Sequence[float], b: Sequence[float], reach: float, wide: float, tip: float, colour: Colour) -> None:
        x0, x1 = max(0, int(min(a[0], b[0]) - reach)), min(self.width, int(max(a[0], b[0]) + reach) + 1)
        y0, y1 = max(0, int(min(a[1], b[1]) - reach)), min(self.height, int(max(a[1], b[1]) + reach) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
        dx, dy = b[0] - a[0], b[1] - a[1]
        t = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / max(dx * dx + dy * dy, 1e-6), 0.0, 1.0)
        distance = np.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
        cover = np.clip((wide + (tip - wide) * t) / 2 - distance + 0.5, 0.0, 1.0)
        here = (slice(y0, y1), slice(x0, x1))
        self.rgb[here] += (np.asarray(colour, dtype=np.float32) - self.rgb[here]) * cover[..., None]
        self.alpha[here] = np.maximum(self.alpha[here], cover)

    def picture(self) -> Image:
        return np.concatenate([self.rgb, self.alpha[..., None]], axis=-1)


def _mix(a: Colour, b: Colour, share: float) -> tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + (b[2] - a[2]) * share)


def opaque(rgb: Image) -> Image:
    return np.concatenate([rgb[..., :3], np.ones((*rgb.shape[:2], 1), dtype=np.float32)], axis=-1)


def tile(name: str, size: int, nodes: dict[str, Node]) -> Image:
    """The colour of a tiling surface, with its hollows already darkened."""
    graph = {"name": name, "size": size, "nodes": nodes, "outputs": {"basecolor": "basecolor"}}
    return texgraph.evaluate(graph)["basecolor"].astype(np.float32)


def _pine_branch(width: int, height: int, seed: int) -> Image:
    """A flat fir branch that grows upwards: a twig with side twigs, and needles on all of them."""
    draw = np.random.default_rng(seed)
    dark, mid, fresh = (0.15, 0.24, 0.13), (0.27, 0.40, 0.19), (0.45, 0.56, 0.27)
    canvas = Canvas(width, height, _mix(dark, mid, 0.6))

    def needles(a: tuple[float, float], b: tuple[float, float], long: float, shade: float) -> None:
        run = math.hypot(b[0] - a[0], b[1] - a[1])
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        count = max(2, int(run / 5.0))
        for i in range(count):
            t = (i + draw.uniform(0.0, 0.8)) / count
            at = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            for side in (-1.0, 1.0):
                turn = heading + side * math.radians(draw.uniform(28.0, 52.0))
                reach = long * draw.uniform(0.75, 1.1) * (1.0 - 0.35 * t)
                colour = _mix(dark, mid, min(1.0, shade + draw.uniform(-0.15, 0.3)))
                colour = _mix(colour, fresh, max(0.0, t - 0.35) * draw.uniform(0.5, 1.2))
                end = (at[0] + math.cos(turn) * reach, at[1] + math.sin(turn) * reach)
                canvas.stroke(at, end, 5.2, 2.2, colour)

    middle, foot, top = width / 2, 4.0, height * 0.955
    long = height * 0.040
    twigs = 13
    for layer, shade in ((0, 0.1), (1, 0.55)):  # a darker layer behind a lighter one
        for i in range(twigs):
            t = 0.05 + 0.9 * (i + 0.5 * layer) / twigs
            # Widest at a third of the length
            share = math.sin(math.pi * min(1.0, t * 0.82 + 0.20)) ** 0.8
            for side in (-1.0, 1.0):
                run = (width * 0.47 - long * 0.5) * share * draw.uniform(0.82, 1.0)
                lean = math.radians(draw.uniform(44.0, 58.0))
                start = (middle, foot + (top - foot) * t)
                end = (middle + side * run, min(top, start[1] + run / math.tan(lean) * 0.8))
                canvas.stroke(start, end, 4.0, 2.0, (0.20, 0.14, 0.09))
                needles(start, end, long, shade)
    canvas.stroke((middle, 0.0), (middle, top), 9.0, 3.0, (0.22, 0.155, 0.10))
    needles((middle, foot + 0.25 * top), (middle, top), long * 1.1, 0.7)
    return canvas.picture()


def _bark() -> dict[str, Node]:
    return {
        "plates_raw": {"op": "cells", "kind": "F2F1", "scale": 4, "seed": 81},
        "plates_tall": {"op": "transform", "input": "plates_raw", "tiling": [2.0, 1.0]},
        "sway": {"op": "noise", "scale": 4, "octaves": 3, "seed": 82},
        "plates": {"op": "warp", "input": "plates_tall", "gradient": "sway", "intensity": 0.0025},
        "cracks": {"op": "levels", "input": "plates", "in_low": 0.02, "in_high": 0.28},
        "grain": {"op": "noise", "scale": 14, "octaves": 5, "roughness": 0.6, "seed": 83},
        "height": {"op": "blend", "a": "cracks", "b": "grain", "mode": "overlay", "opacity": 0.6},
        "ao": {"op": "height_to_ao", "input": "height", "depth": 0.03, "radius": 0.03},
        "colour": town_textures.ramp("height", (0.105, 0.075, 0.055), (0.255, 0.185, 0.135), (0.40, 0.31, 0.235)),
        "basecolor": {"op": "blend", "a": "colour", "b": "ao", "mode": "multiply", "opacity": 0.7},
    }


def pine(size: int = 1024) -> Image:
    atlas = np.empty((size, size, 4), dtype=np.float32)
    for index, (low, high) in enumerate(PINE_CELLS):
        left, right = round(low * size), round(high * size)
        atlas[:, left:right] = _pine_branch(right - left, size, 91 + index)
    left = round(PINE_CELLS[-1][1] * size)
    atlas[:, left:] = np.tile(opaque(tile("bark", size // 4, _bark())), (4, 1, 1))
    return atlas


def grass(size: int = 512) -> Image:
    """Two tufts of blades side by side, the second with seed heads."""
    atlas = np.empty((size, size, 4), dtype=np.float32)
    root, blade, sunny = (0.13, 0.17, 0.065), (0.27, 0.36, 0.13), (0.50, 0.54, 0.24)
    for index, (low, high) in enumerate(GRASS_CELLS):
        left, right = round(low * size), round(high * size)
        width = right - left
        draw = np.random.default_rng(95 + index)
        canvas = Canvas(width, size, _mix(root, blade, 0.7))
        count = 44
        for i in range(count):
            front = i / count
            foot = (width * draw.uniform(0.36, 0.64), 0.0)
            high_share = draw.uniform(0.45, 0.97) * (1.0 - 0.25 * front)
            bend = (foot[0] / width - 0.5) * draw.uniform(0.9, 2.4) * width * 1.15 + draw.uniform(-0.08, 0.08) * width
            steps, last = 9, foot
            tone = draw.uniform(0.0, 0.45) + 0.35 * front
            for k in range(1, steps + 1):
                t = k / steps
                at = (float(np.clip(foot[0] + bend * t * t, 4, width - 4)), size * high_share * (t - 0.12 * t * t))
                colour = _mix(_mix(root, blade, min(1.0, 0.25 + 1.3 * t)), sunny, max(0.0, t - 0.3) * (tone + 0.3))
                canvas.stroke(last, at, 9.0 * (1.02 - (k - 1) / steps), 9.0 * (1.02 - t) + 1.2, colour)
                last = at
            if index == 1 and i % 5 == 0:  # an ear of seeds
                for k in range(7):
                    out = (-1) ** k * 5.0
                    start = (last[0], last[1] - 5.0 * k)
                    canvas.stroke(start, (start[0] + out, start[1] + 9.0), 6.0, 2.5, (0.62, 0.53, 0.30))
        atlas[:, left:right] = canvas.picture()
    return atlas


def _rock_nodes() -> dict[str, Node]:
    """Weathered rock: soft layers, a net of cracks, and lichen where the stone is smooth."""
    return {
        "broad": {"op": "noise", "scale": 3, "octaves": 6, "roughness": 0.58, "seed": 101},
        "layers_raw": {"op": "noise", "scale": 2, "octaves": 5, "roughness": 0.55, "seed": 102},
        "layers": {"op": "transform", "input": "layers_raw", "tiling": [1.0, 5.0]},
        "cells": {"op": "cells", "kind": "F2F1", "scale": 3, "seed": 103},
        "sway": {"op": "noise", "scale": 5, "octaves": 4, "seed": 104},
        "cracked": {"op": "warp", "input": "cells", "gradient": "sway", "intensity": 0.004},
        "cracks": {"op": "levels", "input": "cracked", "in_low": 0.0, "in_high": 0.045, "out_low": 0.35, "out_high": 1.0},
        "where": {"op": "noise", "scale": 3, "octaves": 2, "seed": 107},
        "where_mask": {"op": "histogram_scan", "input": "where", "position": 0.5, "contrast": 0.5},
        "one": {"op": "uniform", "value": [1.0]},
        "crack_some": {"op": "blend", "a": "one", "b": "cracks", "mask": "where_mask", "mode": "copy"},
        "grain": {"op": "noise", "scale": 26, "octaves": 5, "roughness": 0.65, "seed": 105},
        "mass": {"op": "blend", "a": "broad", "b": "layers", "mode": "overlay", "opacity": 0.7},
        "rough": {"op": "blend", "a": "mass", "b": "grain", "mode": "overlay", "opacity": 0.55},
        "height": {"op": "blend", "a": "rough", "b": "crack_some", "mode": "multiply", "opacity": 0.6},
        "ao": {"op": "height_to_ao", "input": "height", "depth": 0.03, "radius": 0.02},
        "tone": {"op": "levels", "input": "height", "in_low": 0.15, "in_high": 0.75},
        "stone": town_textures.ramp("tone", (0.235, 0.225, 0.215), (0.43, 0.41, 0.385), (0.62, 0.595, 0.555)),
        "patches": {"op": "noise", "scale": 5, "octaves": 6, "roughness": 0.65, "seed": 106},
        "patch_mask": {"op": "histogram_scan", "input": "patches", "position": 0.4, "contrast": 0.55},
        "lichen": {"op": "uniform", "value": [0.40, 0.41, 0.29]},
        "colour": {"op": "blend", "a": "stone", "b": "lichen", "mask": "patch_mask", "opacity": 0.35},
        "basecolor": {"op": "blend", "a": "colour", "b": "ao", "mode": "multiply", "opacity": 0.7},
    }


def rock(size: int = 1024) -> Image:
    return opaque(tile("rock", size, _rock_nodes()))


def ruin() -> Image:
    return opaque(town_textures.draw("cut_stone")["albedo"])


def lantern(size: int = 256) -> Image:
    """Wood on the left half, with the grain along V; iron and lit glass on the right."""
    wood = town_textures.draw("beam")["albedo"][..., :3]
    step = wood.shape[0] // size
    atlas = np.ones((size, size, 4), dtype=np.float32)
    atlas[..., :3] = np.transpose(wood[::step, ::step], (1, 0, 2))
    atlas[: size // 2, size // 2 :, :3] = (0.16, 0.16, 0.17)
    atlas[size // 2 :, size // 2 :, :3] = (1.0, 0.83, 0.52)
    return atlas
