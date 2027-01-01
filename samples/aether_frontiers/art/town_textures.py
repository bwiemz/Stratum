"""The seamless textures of the Aether Frontiers town kit, made from noise and patterns with BlenderAgent's `texgraph`.

Every texture is a graph of operations and always comes out the same, so the town has no picture files as sources.
`TEXTURES` says how many metres one tile covers; `town_kit.py` lays out its UVs with that.
Lengths inside a graph are shares of a tile, and +V is up (or along the beam for wood, where the grain runs along U).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from agent import texgraph  # pyright: ignore[reportMissingImports]  # only exists inside Blender

Node = dict[str, Any]
Image = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Texture:
    """One tiling surface: its size in pixels, the metres a tile covers, and the graph that draws it."""

    size: int
    metres: float
    nodes: dict[str, Node]


def _finish(
    nodes: dict[str, Node], *, depth: float, ao_radius: float, rough: tuple[float, float], rough_from: str = "grain"
) -> dict[str, Node]:
    """Adds the maps every surface has to a graph that ends in `height` and `colour`; `depth` is the relief in tiles."""
    return nodes | {
        "normal": {"op": "height_to_normal", "input": "height", "depth": depth},
        "ao": {"op": "height_to_ao", "input": "height", "depth": depth, "radius": ao_radius},
        "basecolor": {"op": "blend", "a": "colour", "b": "ao", "mode": "multiply", "opacity": 0.55},
        "roughness": {"op": "levels", "input": rough_from, "out_low": rough[0], "out_high": rough[1]},
    }


def ramp(source: str, *colours: tuple[float, float, float]) -> Node:
    """Colours a grey image, dark to light, with evenly spaced stops."""
    last = len(colours) - 1
    return {"op": "gradient_map", "input": source, "stops": [[i / last, *c] for i, c in enumerate(colours)]}


def _plaster() -> dict[str, Node]:
    return _finish(
        {
            "clouds": {"op": "noise", "scale": 3, "octaves": 5, "roughness": 0.55, "seed": 21},
            "grain": {"op": "noise", "scale": 48, "octaves": 4, "roughness": 0.6, "seed": 22},
            "strokes_raw": {"op": "noise", "scale": 14, "octaves": 3, "seed": 23},
            "strokes_long": {"op": "directional_blur", "input": "strokes_raw", "angle": 20.0, "length": 0.05},
            "strokes": {"op": "levels", "input": "strokes_long", "in_low": 0.3, "in_high": 0.7},
            "height": {"op": "blend", "a": "strokes", "b": "grain", "mode": "copy", "opacity": 0.35},
            "tone_wide": {"op": "levels", "input": "clouds", "in_low": 0.25, "in_high": 0.75},
            "tone": {"op": "blend", "a": "tone_wide", "b": "height", "mode": "overlay", "opacity": 0.45},
            "colour": ramp("tone", (0.71, 0.66, 0.57), (0.83, 0.79, 0.70), (0.90, 0.87, 0.80)),
        },
        depth=0.005,
        ao_radius=0.01,
        rough=(0.82, 0.96),
    )


def _wood(
    *, boards: int, dark: tuple[float, float, float], mid: tuple[float, float, float], light: tuple[float, float, float]
) -> dict[str, Node]:
    """Weathered wood with the grain along U: `boards` planks across the tile, or 0 for one plain beam surface."""
    nodes: dict[str, Node] = {
        "fibre_noise": {"op": "noise", "scale": 4, "octaves": 5, "roughness": 0.6, "seed": 31},
        "fibres": {"op": "transform", "input": "fibre_noise", "tiling": [1.0, 12.0]},
        "sway": {"op": "noise", "scale": 3, "octaves": 2, "seed": 32},
        "grain": {"op": "warp", "input": "fibres", "gradient": "sway", "intensity": 0.004},
        "split_noise": {"op": "noise", "scale": 3, "octaves": 3, "roughness": 0.5, "seed": 33},
        "split_long": {"op": "transform", "input": "split_noise", "tiling": [1.0, 9.0]},
        "splits": {
            "op": "curve",
            "input": "split_long",
            "points": [[0.0, 1.0], [0.47, 1.0], [0.5, 0.0], [0.53, 1.0], [1.0, 1.0]],
        },
        "split_where": {"op": "noise", "scale": 5, "octaves": 2, "seed": 34},
        "split_mask": {"op": "histogram_scan", "input": "split_where", "position": 0.42, "contrast": 0.7},
        "one": {"op": "uniform", "value": [1.0]},
        "cracks": {"op": "blend", "a": "one", "b": "splits", "mask": "split_mask", "mode": "copy"},
        "surface_low": {"op": "levels", "input": "grain", "in_low": 0.25, "in_high": 0.75, "out_low": 0.55},
        "surface": {"op": "blend", "a": "surface_low", "b": "cracks", "mode": "multiply", "opacity": 0.7},
    }
    if boards:
        nodes |= {
            "board_mask": {"op": "bricks", "x_count": 1, "y_count": boards, "row_offset": 0.5, "gap": 0.006, "bevel": 0.008},
            "per_board": {"op": "flood_fill_random", "input": "board_mask", "seed": 35},
            "height": {"op": "blend", "a": "surface", "b": "board_mask", "mode": "multiply"},
            "tone_mix": {"op": "blend", "a": "surface", "b": "per_board", "mode": "overlay", "opacity": 0.55},
            "tone": {"op": "blend", "a": "tone_mix", "b": "board_mask", "mode": "multiply", "opacity": 0.8},
        }
    else:
        nodes |= {
            "height": {"op": "levels", "input": "surface"},
            "worn": {"op": "noise", "scale": 2, "octaves": 3, "seed": 36},
            "tone": {"op": "blend", "a": "surface", "b": "worn", "mode": "overlay", "opacity": 0.5},
        }
    nodes["colour"] = ramp("tone", dark, mid, light)
    return _finish(nodes, depth=0.012, ao_radius=0.01, rough=(0.68, 0.9))


def _roof(
    *,
    across: int,
    rows: int,
    seed: int,
    low: tuple[float, float, float],
    mid: tuple[float, float, float],
    high: tuple[float, float, float],
    stain: tuple[float, float, float],
    bend: float,
) -> dict[str, Node]:
    """Overlapping tiles in staggered rows: each is thickest at its lower edge and slides under the row above it."""
    return _finish(
        {
            "grid": {"op": "bricks", "x_count": across, "y_count": rows, "row_offset": 0.5, "gap": 0.004, "bevel": 0.004},
            "uneven": {"op": "noise", "scale": 9, "octaves": 2, "seed": seed},
            "mask": {"op": "warp", "input": "grid", "gradient": "uneven", "intensity": bend},
            "per_tile": {"op": "flood_fill_random", "input": "grid", "seed": seed + 1},
            "slope_up": {"op": "gradient", "axis": "V", "repeat": rows},
            "slope_down": {"op": "invert", "input": "slope_up"},
            "slope": {"op": "levels", "input": "slope_down", "out_low": 0.25, "out_high": 1.0},
            "lift": {"op": "blend", "a": "slope", "b": "per_tile", "mode": "multiply", "opacity": 0.3},
            "grain": {"op": "noise", "scale": 40, "octaves": 4, "roughness": 0.6, "seed": seed + 2},
            "rough_lift": {"op": "blend", "a": "lift", "b": "grain", "mode": "overlay", "opacity": 0.2},
            "height": {"op": "blend", "a": "rough_lift", "b": "mask", "mode": "multiply"},
            "tone_spread": {"op": "levels", "input": "per_tile", "out_low": 0.1, "out_high": 0.9},
            "tone": {"op": "blend", "a": "tone_spread", "b": "grain", "mode": "overlay", "opacity": 0.5},
            "clay": ramp("tone", low, mid, high),
            "weather": {"op": "noise", "scale": 4, "octaves": 6, "roughness": 0.6, "seed": seed + 3},
            "weather_mask": {"op": "histogram_scan", "input": "weather", "position": 0.4, "contrast": 0.35},
            "stain": {"op": "uniform", "value": list(stain)},
            "stained": {"op": "blend", "a": "clay", "b": "stain", "mask": "weather_mask", "opacity": 0.45},
            "shade": {"op": "levels", "input": "slope", "in_low": 0.25, "in_high": 0.55, "out_low": 0.45, "out_high": 1.0},
            "shaded": {"op": "blend", "a": "stained", "b": "shade", "mode": "multiply", "opacity": 0.7},
            "colour": {"op": "blend", "a": "shaded", "b": "mask", "mode": "multiply", "opacity": 0.6},
        },
        depth=0.018,
        ao_radius=0.02,
        rough=(0.7, 0.92),
    )


def _masonry() -> dict[str, Node]:
    """Roughly squared stones in courses, with their joints knocked about so that no line is straight."""
    return _finish(
        {
            "courses": {"op": "bricks", "x_count": 5, "y_count": 8, "row_offset": 0.5, "gap": 0.008, "bevel": 0.008},
            "wander": {"op": "noise", "scale": 7, "octaves": 2, "roughness": 0.4, "seed": 51},
            "mask": {"op": "warp", "input": "courses", "gradient": "wander", "intensity": 0.0016},
            "per_stone": {"op": "flood_fill_random", "input": "mask", "seed": 52},
            "round": {"op": "bevel", "input": "mask", "width": 0.018},
            "tilt": {"op": "flood_fill_gradient", "input": "mask", "angle_random": 180.0, "seed": 53},
            "grain": {"op": "noise", "scale": 20, "octaves": 6, "roughness": 0.62, "seed": 54},
            "tilted": {"op": "blend", "a": "round", "b": "tilt", "mode": "multiply", "opacity": 0.3},
            "raised": {"op": "blend", "a": "tilted", "b": "per_stone", "mode": "multiply", "opacity": 0.25},
            "height": {"op": "blend", "a": "raised", "b": "grain", "mode": "overlay", "opacity": 0.45},
            "tone_spread": {"op": "levels", "input": "per_stone", "out_low": 0.15, "out_high": 0.85},
            "tone": {"op": "blend", "a": "tone_spread", "b": "grain", "mode": "overlay", "opacity": 0.75},
            "stone": ramp("tone", (0.34, 0.33, 0.32), (0.49, 0.47, 0.44), (0.64, 0.61, 0.55)),
            "mortar": {"op": "uniform", "value": [0.37, 0.34, 0.30]},
            "laid": {"op": "blend", "a": "mortar", "b": "stone", "mask": "mask"},
            "damp": {"op": "noise", "scale": 3, "octaves": 5, "roughness": 0.6, "seed": 55},
            "damp_mask": {"op": "histogram_scan", "input": "damp", "position": 0.4, "contrast": 0.3},
            "moss": {"op": "uniform", "value": [0.30, 0.32, 0.22]},
            "colour": {"op": "blend", "a": "laid", "b": "moss", "mask": "damp_mask", "opacity": 0.3},
        },
        depth=0.02,
        ao_radius=0.02,
        rough=(0.78, 0.96),
    )


def _cut_stone() -> dict[str, Node]:
    """Dressed stone without joints, for copings, steps and the stones of an arch."""
    return _finish(
        {
            "clouds": {"op": "noise", "scale": 4, "octaves": 5, "roughness": 0.6, "seed": 56},
            "grain": {"op": "noise", "scale": 36, "octaves": 4, "roughness": 0.65, "seed": 57},
            "chisel_raw": {"op": "noise", "scale": 22, "octaves": 2, "seed": 58},
            "chisel": {"op": "directional_blur", "input": "chisel_raw", "angle": 65.0, "length": 0.03},
            "pits_raw": {"op": "cells", "kind": "F1", "scale": 18, "seed": 59},
            "pits": {"op": "levels", "input": "pits_raw", "in_low": 0.05, "in_high": 0.2, "out_low": 0.3, "out_high": 1.0},
            "dressed": {"op": "blend", "a": "chisel", "b": "grain", "mode": "overlay", "opacity": 0.6},
            "height": {"op": "blend", "a": "dressed", "b": "pits", "mode": "multiply", "opacity": 0.5},
            "tone_wide": {"op": "levels", "input": "clouds", "in_low": 0.25, "in_high": 0.75},
            "tone": {"op": "blend", "a": "tone_wide", "b": "height", "mode": "overlay", "opacity": 0.6},
            "colour": ramp("tone", (0.44, 0.42, 0.38), (0.58, 0.56, 0.51), (0.70, 0.67, 0.61)),
        },
        depth=0.008,
        ao_radius=0.01,
        rough=(0.76, 0.94),
    )


def _cobbles() -> dict[str, Node]:
    return _finish(
        {
            "cells_sharp": {"op": "cells", "kind": "F2F1", "scale": 11, "seed": 61},
            "cells": {"op": "blur", "input": "cells_sharp", "radius": 0.007},
            "mask": {"op": "levels", "input": "cells", "in_low": 0.12, "in_high": 0.24},
            "dome_raw": {"op": "levels", "input": "cells", "in_low": 0.1, "in_high": 0.6},
            "dome": {"op": "curve", "input": "dome_raw", "points": [[0.0, 0.0], [0.25, 0.62], [0.6, 0.92], [1.0, 1.0]]},
            "per_stone": {"op": "cells", "kind": "ID", "scale": 11, "seed": 61},
            "grain": {"op": "noise", "scale": 30, "octaves": 5, "roughness": 0.6, "seed": 62},
            "raised": {"op": "blend", "a": "dome", "b": "per_stone", "mode": "multiply", "opacity": 0.25},
            "height": {"op": "blend", "a": "raised", "b": "grain", "mode": "overlay", "opacity": 0.3},
            "tone": {"op": "blend", "a": "per_stone", "b": "grain", "mode": "overlay", "opacity": 0.6},
            "stone": ramp("tone", (0.33, 0.32, 0.31), (0.46, 0.44, 0.41), (0.58, 0.55, 0.50)),
            "sand": {"op": "uniform", "value": [0.36, 0.31, 0.24]},
            "colour": {"op": "blend", "a": "sand", "b": "stone", "mask": "mask"},
        },
        depth=0.03,
        ao_radius=0.03,
        rough=(0.7, 0.95),
    )


def _cloth() -> dict[str, Node]:
    """A coarse, nearly white weave; the materials that use it give it their own colour."""
    return _finish(
        {
            "across": {"op": "gradient", "axis": "U", "mirror": True, "repeat": 48},
            "along": {"op": "gradient", "axis": "V", "mirror": True, "repeat": 48},
            "over": {"op": "checker", "count": 48},
            "threads": {"op": "blend", "a": "across", "b": "along", "mask": "over", "mode": "switch"},
            "grain": {"op": "noise", "scale": 12, "octaves": 4, "seed": 71},
            "height": {"op": "blend", "a": "threads", "b": "grain", "mode": "overlay", "opacity": 0.4},
            "fade": {"op": "noise", "scale": 2, "octaves": 4, "seed": 72},
            "tone": {"op": "blend", "a": "fade", "b": "height", "mode": "overlay", "opacity": 0.5},
            "colour": ramp("tone", (0.74, 0.73, 0.70), (0.88, 0.87, 0.85), (0.97, 0.96, 0.94)),
        },
        depth=0.004,
        ao_radius=0.01,
        rough=(0.88, 0.98),
    )


TEXTURES: dict[str, Texture] = {
    "plaster": Texture(1024, 3.0, _plaster()),
    "stone": Texture(1024, 3.0, _masonry()),
    "roof_red": Texture(
        1024,
        2.4,
        _roof(
            across=12,
            rows=8,
            seed=41,
            low=(0.40, 0.17, 0.11),
            mid=(0.56, 0.25, 0.15),
            high=(0.70, 0.37, 0.23),
            stain=(0.24, 0.20, 0.14),
            bend=0.0003,
        ),
    ),
    "roof_slate": Texture(
        1024,
        2.4,
        _roof(
            across=10,
            rows=10,
            seed=46,
            low=(0.20, 0.23, 0.27),
            mid=(0.31, 0.35, 0.40),
            high=(0.44, 0.48, 0.52),
            stain=(0.27, 0.29, 0.21),
            bend=0.0006,
        ),
    ),
    "beam": Texture(
        512, 1.5, _wood(boards=0, dark=(0.13, 0.085, 0.055), mid=(0.27, 0.18, 0.115), light=(0.41, 0.29, 0.195))
    ),
    "planks": Texture(
        512, 1.5, _wood(boards=6, dark=(0.17, 0.115, 0.075), mid=(0.38, 0.27, 0.175), light=(0.55, 0.41, 0.28))
    ),
    "cut_stone": Texture(512, 2.0, _cut_stone()),
    "cobble": Texture(512, 2.0, _cobbles()),
    "cloth": Texture(256, 1.0, _cloth()),
}


def draw(name: str) -> dict[str, Image]:
    """Draws one texture: `albedo` and `normal` as colour images, and `orm` with occlusion, roughness and metal."""
    texture = TEXTURES[name]
    graph = {
        "name": name,
        "size": texture.size,
        "nodes": texture.nodes,
        "outputs": {k: k for k in ("basecolor", "normal", "ao", "roughness")},
    }
    maps = texgraph.evaluate(graph)
    orm = np.stack([maps["ao"], maps["roughness"], np.zeros_like(maps["ao"])], axis=-1).astype(np.float32)
    return {"albedo": maps["basecolor"], "normal": maps["normal"], "orm": orm}
