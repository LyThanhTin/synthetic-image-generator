"""Minimal Phong renderer for indexed triangle meshes (OpenGL 3.3 Core)."""
from pathlib import Path
import numpy as np
from OpenGL import GL


class Renderer:
    def __init__(self, shader_dir=None):
        shader_dir = Path(shader_dir) if shader_dir else Path(__file__).parent / "shaders"
        self.program = self._create_program(shader_dir / "phong.vert", shader_dir / "phong.frag")
        self.uniforms = {
            name: GL.glGetUniformLocation(self.program, name)
            for name in ("projection", "modelview", "K_materials", "I_light", "shininess", "light_pos", "base_color", "pattern_mode", "pattern_scale", "diffuse_texture", "has_diffuse_texture", "preview_mode", "ambient_level", "diffuse_level", "specular_level")
        }
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)

    @staticmethod
    def _compile(path, shader_type):
        source = path.read_text(encoding="utf-8")
        shader = GL.glCreateShader(shader_type)
        GL.glShaderSource(shader, source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(shader).decode("utf-8", errors="replace")
            GL.glDeleteShader(shader)
            raise RuntimeError(f"Shader compilation failed ({path.name}):\n{log}")
        return shader

    def _create_program(self, vertex_path, fragment_path):
        vertex = self._compile(vertex_path, GL.GL_VERTEX_SHADER)
        fragment = self._compile(fragment_path, GL.GL_FRAGMENT_SHADER)
        program = GL.glCreateProgram()
        GL.glAttachShader(program, vertex)
        GL.glAttachShader(program, fragment)
        GL.glLinkProgram(program)
        GL.glDeleteShader(vertex)
        GL.glDeleteShader(fragment)
        if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(program).decode("utf-8", errors="replace")
            GL.glDeleteProgram(program)
            raise RuntimeError(f"Shader linking failed:\n{log}")
        return program

    def render(self, gpu_mesh, projection, modelview, material=None, lighting=None, preview_mode="lit"):
        material = material or {}
        lighting = lighting or {}
        GL.glUseProgram(self.program)
        GL.glUniformMatrix4fv(self.uniforms["projection"], 1, GL.GL_TRUE, np.asarray(projection, dtype=np.float32))
        GL.glUniformMatrix4fv(self.uniforms["modelview"], 1, GL.GL_TRUE, np.asarray(modelview, dtype=np.float32))
        diffuse = float(lighting.get("diffuse", 0.95))
        specular = float(lighting.get("specular", 0.75))
        ambient = float(lighting.get("ambient", 0.55))
        material_matrix = np.array([[0.72]*3, [0.22]*3, [0.18]*3], dtype=np.float32)
        light_matrix = np.array([[diffuse]*3, [specular]*3, [ambient]*3], dtype=np.float32)
        GL.glUniformMatrix3fv(self.uniforms["K_materials"], 1, GL.GL_TRUE, material_matrix)
        GL.glUniformMatrix3fv(self.uniforms["I_light"], 1, GL.GL_TRUE, light_matrix)
        GL.glUniform1f(self.uniforms["ambient_level"], ambient)
        GL.glUniform1f(self.uniforms["diffuse_level"], diffuse)
        GL.glUniform1f(self.uniforms["specular_level"], specular)
        GL.glUniform1f(self.uniforms["shininess"], float(lighting.get("shininess", 32.0)))
        light_pos = lighting.get("position", [3.0, 4.0, 5.0])
        GL.glUniform3f(self.uniforms["light_pos"], *map(float, light_pos))
        color = material.get("color", [1.0, 1.0, 1.0])
        pattern = str(material.get("pattern", "solid")).lower()
        pattern_mode = {"solid": 0, "checker": 1, "stripes": 2}.get(pattern)
        if pattern_mode is None:
            raise ValueError(f"Unsupported material pattern: {pattern}")
        GL.glUniform1i(self.uniforms["pattern_mode"], pattern_mode)
        GL.glUniform1f(self.uniforms["pattern_scale"], float(material.get("pattern_scale", 4.0)))
        GL.glUniform1i(self.uniforms["diffuse_texture"], 0)
        GL.glUniform1i(self.uniforms["preview_mode"], 1 if preview_mode == "texture" else 0)
        for part in gpu_mesh.iter_parts():
            kd = part.material_color or [1.0, 1.0, 1.0]
            tint = [float(color[i]) * float(kd[i]) for i in range(3)]
            GL.glUniform3f(self.uniforms["base_color"], *tint)
            GL.glUniform1i(self.uniforms["has_diffuse_texture"], 1 if part.has_texture else 0)
            if part.has_texture:
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, part.texture)
            part.draw()
            if part.has_texture:
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glUseProgram(0)

    def release(self):
        if getattr(self, "program", 0):
            GL.glDeleteProgram(self.program)
            self.program = 0
