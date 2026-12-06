"""Fullscreen image environment background renderer (OpenGL 3.3)."""
from pathlib import Path
import ctypes
import numpy as np
from PIL import Image
from OpenGL import GL
from .background_config import PRESETS, resolve_image_path

VERTEX = """#version 330 core
layout(location=0) in vec2 position;
layout(location=1) in vec2 texcoord;
out vec2 v_uv;
void main() { v_uv = texcoord; gl_Position = vec4(position, 0.999, 1.0); }
"""
FRAGMENT = """#version 330 core
in vec2 v_uv;
out vec4 FragColor;
uniform sampler2D background_texture;
uniform vec2 uv_scale;
void main() {
    vec2 uv = (v_uv - vec2(0.5)) * uv_scale + vec2(0.5);
    FragColor = texture(background_texture, clamp(uv, vec2(0.0), vec2(1.0)));
}
"""


class BackgroundRenderer:
    """Draw an optional 2D image behind scene geometry without writing depth."""
    def __init__(self):
        self.program = self._program()
        self.texture = int(GL.glGenTextures(1))
        self.vao = int(GL.glGenVertexArrays(1))
        self.vbo = int(GL.glGenBuffers(1))
        vertices = np.array([
            -1, -1, 0, 0,  1, -1, 1, 0,
            -1,  1, 0, 1,  1,  1, 1, 1,
        ], dtype=np.float32)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(8))
        GL.glBindVertexArray(0)
        self.uniforms = {
            "texture": GL.glGetUniformLocation(self.program, "background_texture"),
            "uv_scale": GL.glGetUniformLocation(self.program, "uv_scale"),
        }
        self.signature = None
        self.image_size = (1, 1)
        self.mode = "solid"
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    @staticmethod
    def _compile(source, kind):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(shader).decode("utf-8", errors="replace")
            GL.glDeleteShader(shader)
            raise RuntimeError(f"Background shader compilation failed: {log}")
        return shader

    def _program(self):
        vs = self._compile(VERTEX, GL.GL_VERTEX_SHADER)
        fs = self._compile(FRAGMENT, GL.GL_FRAGMENT_SHADER)
        program = GL.glCreateProgram()
        GL.glAttachShader(program, vs)
        GL.glAttachShader(program, fs)
        GL.glLinkProgram(program)
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(program).decode("utf-8", errors="replace")
            GL.glDeleteProgram(program)
            raise RuntimeError(f"Background shader linking failed: {log}")
        return program

    def set_environment(self, environment=None, scene_path=None):
        env = environment or {}
        mode = str(env.get("mode", "solid")).lower()
        if mode not in ("solid", "image"):
            mode = "solid"
        self.mode = mode
        if mode == "solid":
            self.signature = ("solid",)
            return
        path = resolve_image_path(env, scene_path)
        signature = (mode, str(path), str(env.get("fit", "cover")).lower())
        if signature == self.signature:
            return
        if not path.exists():
            raise FileNotFoundError(f"Environment background image not found: {path}")
        with Image.open(path) as source:
            image = source.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            self.image_size = image.size
            pixels = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, image.width, image.height, 0,
                        GL.GL_RGB, GL.GL_UNSIGNED_BYTE, pixels)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self.signature = signature

    def draw(self, width, height, environment=None):
        if self.mode != "image" or width <= 0 or height <= 0:
            return
        env = environment or {}
        fit = str(env.get("fit", "cover")).lower()
        if fit == "stretch":
            uv_scale = (1.0, 1.0)
        else:
            image_aspect = self.image_size[0] / max(1, self.image_size[1])
            viewport_aspect = width / max(1, height)
            if image_aspect > viewport_aspect:
                uv_scale = (viewport_aspect / image_aspect, 1.0)
            else:
                uv_scale = (1.0, image_aspect / viewport_aspect)
        depth_enabled = GL.glIsEnabled(GL.GL_DEPTH_TEST)
        blend_enabled = GL.glIsEnabled(GL.GL_BLEND)
        depth_mask = GL.glGetBooleanv(GL.GL_DEPTH_WRITEMASK)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(self.program)
        GL.glUniform1i(self.uniforms["texture"], 0)
        GL.glUniform2f(self.uniforms["uv_scale"], *uv_scale)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GL.glBindVertexArray(0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glUseProgram(0)
        GL.glDepthMask(GL.GL_TRUE if depth_mask else GL.GL_FALSE)
        if depth_enabled:
            GL.glEnable(GL.GL_DEPTH_TEST)
        if blend_enabled:
            GL.glEnable(GL.GL_BLEND)

    def release(self):
        if getattr(self, "texture", 0):
            GL.glDeleteTextures([self.texture])
            self.texture = 0
        if getattr(self, "vbo", 0):
            GL.glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if getattr(self, "vao", 0):
            GL.glDeleteVertexArrays(1, [self.vao])
            self.vao = 0
        if getattr(self, "program", 0):
            GL.glDeleteProgram(self.program)
            self.program = 0
