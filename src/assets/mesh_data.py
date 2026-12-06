"""CPU-side mesh representation, independent of an OpenGL context."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class MeshData:
    vertices: np.ndarray
    normals: np.ndarray
    indices: np.ndarray
    colors: np.ndarray | None = None
    texcoords: np.ndarray | None = None
    texture_path: str | None = None
    material_color: list | None = None
    material_name: str | None = None
    submeshes: list | None = None
    material_properties: dict | None = None

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32).reshape(-1, 3)
        self.normals = np.ascontiguousarray(self.normals, dtype=np.float32).reshape(-1, 3)
        self.indices = np.ascontiguousarray(self.indices, dtype=np.uint32).reshape(-1)
        if self.colors is not None:
            self.colors = np.ascontiguousarray(self.colors, dtype=np.float32).reshape(-1, 3)
        if self.texcoords is not None:
            self.texcoords = np.ascontiguousarray(self.texcoords, dtype=np.float32).reshape(-1, 2)
        if len(self.vertices) == 0:
            raise ValueError("Mesh must contain at least one vertex")
        if len(self.normals) != len(self.vertices):
            raise ValueError("Vertex and normal counts must match")
        if self.colors is not None and len(self.colors) != len(self.vertices):
            raise ValueError("Vertex and color counts must match")
        if self.texcoords is not None and len(self.texcoords) != len(self.vertices):
            raise ValueError("Vertex and UV coordinate counts must match")
        if len(self.indices) and int(self.indices.max()) >= len(self.vertices):
            raise ValueError("Mesh index references a missing vertex")
        if self.material_color is not None:
            self.material_color = [float(v) for v in self.material_color]
        if self.material_properties is None:
            self.material_properties = {}
        if self.texture_path:
            self.texture_path = str(Path(self.texture_path))

    @property
    def vertex_count(self):
        return len(self.vertices)

    @property
    def triangle_count(self):
        return len(self.indices) // 3

    @property
    def bounds(self):
        return self.vertices.min(axis=0), self.vertices.max(axis=0)
