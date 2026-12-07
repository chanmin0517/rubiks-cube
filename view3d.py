"""3D cube geometry; no GUI dependency. Coordinates match cube_env.FRAMES."""
import math
from itertools import product
from cube_env import FRAMES, action_index, dot

COLORS = ("#f4f6fb", "#ffd34e", "#ff963f", "#ed5260", "#42cd91", "#4d94ff")


def rotate(v, axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    a, b, d = v
    cross = (y * d - z * b, z * a - x * d, x * b - y * a)
    return tuple(v[i] * c + cross[i] * s + axis[i] * dot(axis, v) * (1 - c)
                 for i in range(3))


def facelet_geometry():
    result = []
    for normal, right, up in FRAMES:
        for row in range(3):
            for col in range(3):
                position = tuple(normal[i] + (col - 1) * right[i] + (1 - row) * up[i]
                                 for i in range(3))
                result.append((position, normal, right, up))
    return result


FACELETS = facelet_geometry()


def polygons(state, action=None, progress=0.0):
    """Return (vertices, normal, color) for 26 bodies and 54 stickers.

    Animate the pre-turn state. At progress=1 its geometry equals the logical
    post-turn state; the viewer then commits the move and snaps to integer axes.
    """
    index = action_index(action) if action is not None else None
    axis = FRAMES[index // 2][0] if index is not None else None
    angle = (-1 if index is not None and index % 2 == 0 else 1) * math.pi / 2 * progress
    result = []

    def add(position, normal, right, up, offset, half, color):
        center = tuple(position[i] + normal[i] * offset for i in range(3))
        vertices = [tuple(center[i] + half * (a * right[i] + b * up[i]) for i in range(3))
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        if axis is not None and dot(position, axis) == 1:
            vertices = [rotate(v, axis, angle) for v in vertices]
            normal = rotate(normal, axis, angle)
        result.append((vertices, normal, color))

    for position in product((-1, 0, 1), repeat=3):
        if position == (0, 0, 0):
            continue
        for normal, right, up in FRAMES:
            add(position, normal, right, up, 0.46, 0.46, "#202b40")
    for color, (position, normal, right, up) in zip(state, FACELETS):
        add(position, normal, right, up, 0.466, 0.385, COLORS[color])
    return result


def scene(state, width, height, yaw=-0.55, pitch=0.42, zoom=1.0,
          action=None, progress=0.0):
    """Project 3D polygons using perspective and sort from far to near."""
    def camera(v):
        return rotate(rotate(v, (0, 1, 0), yaw), (1, 0, 0), pitch)

    distance = 8.0
    scale = min(width, height) * 1.2 * zoom
    result = []
    for vertices, normal, color in polygons(state, action, progress):
        vertices = [camera(v) for v in vertices]
        normal = camera(normal)
        center = tuple(sum(v[i] for v in vertices) / 4 for i in range(3))
        to_eye = (-center[0], -center[1], distance - center[2])
        if dot(normal, to_eye) <= 0:
            continue
        points = [(width / 2 + scale * x / (distance - z),
                   height / 2 - scale * y / (distance - z)) for x, y, z in vertices]
        result.append((center[2], points, color))
    return sorted(result, key=lambda item: item[0])
