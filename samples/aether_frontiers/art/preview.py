"""Small daylight pictures of models, to judge them before they go into the engine."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]  # only exists inside Blender
from mathutils import Vector  # pyright: ignore[reportMissingImports]  # only exists inside Blender


def pictures(
    objects: Sequence[bpy.types.Object],
    folder: Path,
    *,
    width: int = 720,
    height: int = 560,
    towards: Sequence[float] = (0.62, -0.9, 0.42),
) -> list[Path]:
    """Renders each object alone, seen from the direction `towards`, into `<folder>/<name>.png`."""
    scene = bpy.context.scene
    folder.mkdir(parents=True, exist_ok=True)
    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.65, 0.8, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.7
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (0.75, 0.15, 0.75)
    ground_mesh = bpy.data.meshes.new("Ground")
    ground_mesh.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new("Ground", ground_mesh)
    helpers = (camera, sun, ground)
    for helper in helpers:
        scene.collection.objects.link(helper)
    scene.world, scene.camera = world, camera
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.threads_mode, scene.render.threads = "FIXED", 10
    written = []
    for shown in objects:
        for other in objects:
            other.hide_render = other is not shown
        corners = [shown.matrix_world @ Vector(c) for c in shown.bound_box]
        low = Vector(min(c[i] for c in corners) for i in range(3))
        high = Vector(max(c[i] for c in corners) for i in range(3))
        centre = (low + high) / 2
        camera.location = centre + Vector(towards).normalized() * (high - low).length * 1.75
        camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
        path = folder / f"{shown.name}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        written.append(path)
    for other in objects:
        other.hide_render = False
    for helper in helpers:
        bpy.data.objects.remove(helper)
    return written
