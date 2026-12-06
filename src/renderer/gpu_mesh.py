"""Upload CPU mesh geometry and optional diffuse texture to OpenGL."""
import ctypes
from pathlib import Path
import numpy as np
from PIL import Image
from OpenGL import GL


class GPUMesh:
    def __init__(self, mesh_data, default_color=(1.0, 1.0, 1.0)):
        self.parts = None
        if mesh_data.submeshes:
            self.parts = [GPUMesh(part, default_color=default_color) for part in mesh_data.submeshes]
            self.index_count = sum(part.index_count for part in self.parts)
            self.texture = 0
            self.material_color = None
            return
        self.material_color = mesh_data.material_color
        if mesh_data.indices.size == 0:
            raise ValueError("Cannot render a mesh without triangle indices")
        self.index_count = int(mesh_data.indices.size)
        self.texture = 0
        colors = mesh_data.colors
        if colors is None:
            colors = np.tile(np.asarray(default_color, dtype=np.float32), (mesh_data.vertex_count, 1))
        elif colors.max(initial=0.0) > 1.0:
            colors = colors / 255.0
        texcoords = mesh_data.texcoords
        if texcoords is None:
            texcoords = np.zeros((mesh_data.vertex_count, 2), dtype=np.float32)
        interleaved = np.ascontiguousarray(
            np.concatenate((mesh_data.vertices, colors, mesh_data.normals, texcoords), axis=1),
            dtype=np.float32,
        )
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, interleaved.nbytes, interleaved, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, mesh_data.indices.nbytes, mesh_data.indices, GL.GL_STATIC_DRAW)
        stride = 11 * 4
        for location, size, offset in (
            (0, 3, 0), (1, 3, 3 * 4), (2, 3, 6 * 4), (3, 2, 9 * 4)
        ):
            GL.glEnableVertexAttribArray(location)
            GL.glVertexAttribPointer(location, size, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(offset))
        GL.glBindVertexArray(0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        if mesh_data.texture_path:
            self._load_texture(Path(mesh_data.texture_path))

    def _load_texture(self, path):
        if not path.exists():
            raise FileNotFoundError(f"Diffuse texture not found: {path}")
        with Image.open(path) as source:
            image = source.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            width, height = image.size
            pixels = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
        self.texture = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_SRGB8, width, height, 0,
                        GL.GL_RGB, GL.GL_UNSIGNED_BYTE, pixels)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    @property
    def has_texture(self):
        return any(part.has_texture for part in self.parts) if self.parts is not None else bool(self.texture)

    def iter_parts(self):
        return self.parts if self.parts is not None else [self]

    def draw(self):
        if self.parts is not None:
            for part in self.parts: part.draw()
            return
        GL.glBindVertexArray(self.vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self.index_count, GL.GL_UNSIGNED_INT, None)
        GL.glBindVertexArray(0)

    def release(self):
        if self.parts is not None:
            for part in self.parts: part.release()
            self.parts = None
            return
        if getattr(self, "vao", 0):
            GL.glDeleteVertexArrays(1, [self.vao])
            GL.glDeleteBuffers(1, [self.vbo, self.ebo])
            self.vao = 0
        if getattr(self, "texture", 0):
            GL.glDeleteTextures([self.texture])
            self.texture = 0
