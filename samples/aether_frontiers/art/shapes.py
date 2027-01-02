"""Round and flat parts for the figures and props of Aether Frontiers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from mathutils import Vector  # pyright: ignore[reportMissingImports]  # only exists inside Blender

from nature_kit import Model

Ring = tuple[Vector, float, float]  # middle, half width along X, half depth along Y


class Figure(Model):
    """A model from simple round and flat parts. Its picture is divided into `across` x `across` fields, whose names are in
    `fields` from the bottom left, and every part takes its surface from one of them."""

    fields: tuple[str, ...] = ()
    across = 1

    @classmethod
    def place(cls, field: str, u: float, v: float) -> tuple[float, float]:
        """A spot in a field, a little inside its edges, so that the neighbours do not bleed in."""
        row, column = divmod(cls.fields.index(field), cls.across)
        return (column + 0.04 + 0.92 * u) / cls.across, (row + 0.04 + 0.92 * v) / cls.across

    def stack(self, rings: Sequence[Ring], field: str, sides: int = 12, *, inside: bool = False) -> None:
        """An upright body through flat rings, from the lowest to the highest. `inside` shows the inner side as well."""
        slopes = self._slopes([(m.z, (a + b) / 2) for m, a, b in rings])
        rows, uvs, normals = [], [], []
        for k, (middle, wide, deep) in enumerate(rings):
            turns = [math.tau * i / sides for i in range(sides + 1)]
            rows.append([middle + Vector((math.cos(a) * wide, math.sin(a) * deep, 0.0)) for a in turns])
            uvs.append([self.place(field, i / sides, k / (len(rings) - 1)) for i in range(sides + 1)])
            flat, up = slopes[k]
            normals.append(
                [
                    Vector((math.cos(a) * deep, math.sin(a) * wide, 0.0)).normalized() * flat + Vector((0.0, 0.0, up))
                    for a in turns
                ]
            )
        self.grid(rows, uvs, normals)
        if inside:
            self.grid([row[::-1] for row in rows], [row[::-1] for row in uvs], [[-n for n in row[::-1]] for row in normals])

    @staticmethod
    def _slopes(profile: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        """For every (height, radius) of a turned shape the direction of its surface: outwards and up."""
        out = []
        for k in range(len(profile)):
            low, high = profile[max(0, k - 1)], profile[min(len(profile) - 1, k + 1)]
            rise, widen = high[0] - low[0], high[1] - low[1]
            size = math.hypot(rise, widen) or 1.0
            out.append((rise / size, -widen / size))
        return out

    def limb(self, path: Sequence[tuple[Vector, float]], field: str, sides: int = 8) -> None:
        """A round tube through (middle, radius) points in any direction, closed at its end."""
        rows, uvs, normals = [], [], []
        for k, (middle, radius) in enumerate(path):
            along = (path[min(len(path) - 1, k + 1)][0] - path[max(0, k - 1)][0]).normalized()
            hint = Vector((0.0, 1.0, 0.0)) if abs(along.y) < 0.8 else Vector((1.0, 0.0, 0.0))
            a = hint.cross(along).normalized()
            b = along.cross(a)
            outwards = [a * math.cos(t) + b * math.sin(t) for t in (math.tau * i / sides for i in range(sides + 1))]
            rows.append([middle + d * radius for d in outwards])
            uvs.append([self.place(field, i / sides, k / len(path)) for i in range(sides + 1)])
            normals.append(outwards)
        last, before = path[-1][0], path[-2][0]
        ahead = (last - before).normalized()
        rows.append([last + ahead * path[-1][1] * 0.5] * (sides + 1))
        uvs.append([self.place(field, i / sides, 1.0) for i in range(sides + 1)])
        normals.append([ahead] * (sides + 1))
        self._sheet(rows, uvs, normals)

    def ball(
        self,
        middle: Vector,
        size: Vector,
        field: str | Callable[[float, float], tuple[float, float]],
        *,
        sides: int = 10,
        rows: int = 6,
        low: float = -1.0,
        high: float = 1.0,
    ) -> None:
        """An egg, or the part of it between the heights `low` and `high` (from -1 to 1)."""
        points, uvs, normals = [], [], []
        start, end = math.asin(low), math.asin(high)
        for r in range(rows + 1):
            tilt = start + (end - start) * r / rows
            ring = [(math.tau * i / sides - math.pi / 2, i / sides) for i in range(sides + 1)]
            dirs = [Vector((math.cos(a) * math.cos(tilt), math.sin(a) * math.cos(tilt), math.sin(tilt))) for a, _ in ring]
            points.append([middle + Vector((d.x * size.x, d.y * size.y, d.z * size.z)) for d in dirs])
            uvs.append([self.place(field, u, r / rows) if isinstance(field, str) else field(u, r / rows) for _, u in ring])
            normals.append([Vector((d.x / size.x, d.y / size.y, d.z / size.z)).normalized() for d in dirs])
        self._sheet(points, uvs, normals)

    def _sheet(self, rows: list[list[Vector]], uvs: list[list[tuple[float, float]]], normals: list[list[Vector]]) -> None:
        """Like `grid`, but leaves out the halves of quads that shrink to nothing at a tip."""
        made = [[self.point(p, normals[r][c]) for c, p in enumerate(row)] for r, row in enumerate(rows)]
        for r in range(len(rows) - 1):
            for c in range(len(rows[r]) - 1):
                ring = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
                if (rows[r][c] - rows[r][c + 1]).length < 1e-6:
                    ring.pop(1)
                elif (rows[r + 1][c] - rows[r + 1][c + 1]).length < 1e-6:
                    ring.pop(2)
                self.face([made[i][j] for i, j in ring], [uvs[i][j] for i, j in ring])

    def bar(self, a: Vector, b: Vector, wide: float, deep: float, field: str) -> None:
        """A straight piece with four flat sides and two ends."""
        along = (b - a).normalized()
        side = along.cross(Vector((0.0, 1.0, 0.0)) if abs(along.y) < 0.8 else Vector((0.0, 0.0, 1.0))).normalized() * (
            wide / 2
        )
        front = side.cross(along).normalized() * (deep / 2)
        points = [end + side * x + front * y for end in (a, b) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        faces = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
        centre = (a + b) / 2
        for face in faces:
            corners = [points[i] for i in face]
            normal = (corners[1] - corners[0]).cross(corners[2] - corners[0])
            if normal.dot(sum(corners, Vector()) / 4 - centre) < 0.0:
                corners.reverse()
            spots = [self.place(field, x, y) for x, y in ((0.4, 0.1), (0.6, 0.1), (0.6, 0.9), (0.4, 0.9))]
            self.face([self.point(p) for p in corners], spots, smooth=False)
