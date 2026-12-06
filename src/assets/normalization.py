"""Non-destructive model normalization helpers."""
import numpy as np


def mesh_vertex_groups(mesh_data):
    """Yield vertex arrays from a mesh and all nested material submeshes."""
    stack = [mesh_data]
    while stack:
        mesh = stack.pop()
        if mesh.submeshes:
            stack.extend(mesh.submeshes)
        if len(mesh.vertices):
            yield mesh.vertices


def normalization_for_mesh(mesh_data, target_size=2.0):
    """Return (uniform_scale, AABB_center) for a target longest-axis size."""
    groups = list(mesh_vertex_groups(mesh_data))
    if not groups:
        return 1.0, [0.0, 0.0, 0.0]
    vertices = np.concatenate(groups, axis=0)
    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    longest = float(np.max(maximum - minimum))
    if not np.isfinite(longest) or longest <= 1e-8:
        return 1.0, [0.0, 0.0, 0.0]
    center = ((minimum + maximum) * 0.5).astype(float).tolist()
    return float(target_size / longest), center
