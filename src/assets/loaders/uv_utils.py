"""Helpers for generating per-face planar UV coordinates for meshes without UVs."""
import numpy as np


def planar_face_uvs(points):
    """Project a polygon onto its dominant plane and normalize UVs to [0, 1].

    The returned coordinates are local to one polygon. Callers should duplicate
    vertices per face so adjacent faces can use independent UV layouts.
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    if len(points) < 3:
        return np.zeros((len(points), 2), dtype=np.float32)

    # Newell's method is stable for arbitrary planar polygons, including quads.
    normal = np.zeros(3, dtype=np.float64)
    for i, current in enumerate(points):
        nxt = points[(i + 1) % len(points)]
        normal[0] += (current[1] - nxt[1]) * (current[2] + nxt[2])
        normal[1] += (current[2] - nxt[2]) * (current[0] + nxt[0])
        normal[2] += (current[0] - nxt[0]) * (current[1] + nxt[1])
    drop_axis = int(np.argmax(np.abs(normal)))
    axes = [axis for axis in range(3) if axis != drop_axis]
    projected = points[:, axes].astype(np.float64)
    minimum = projected.min(axis=0)
    extent = projected.max(axis=0) - minimum
    extent[extent < 1e-8] = 1.0
    uv = (projected - minimum) / extent
    return uv.astype(np.float32)
