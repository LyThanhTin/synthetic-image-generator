"""Multi-pass scene capture using the same OpenGL geometry and camera state."""
from pathlib import Path
import numpy as np
from OpenGL import GL
from src.dataset.framebuffer import CaptureFramebuffer
from src.renderer.background import BackgroundRenderer
from src.scene.transform import object_model_matrix


class SceneCapture:
    def __init__(self, width=640, height=480, shader_dir=None):
        self.width, self.height = int(width), int(height)
        self.framebuffer = CaptureFramebuffer(width, height)
        self.background_renderer = BackgroundRenderer()
        shader_dir = Path(shader_dir) if shader_dir else Path(__file__).resolve().parents[1] / "renderer" / "shaders"
        self.id_program = self._program(shader_dir / "id.vert", shader_dir / "id.frag")
        self.id_uniforms = {n: GL.glGetUniformLocation(self.id_program, n) for n in ("projection", "modelview", "instance_id")}

    @staticmethod
    def _compile(path, kind):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, path.read_text(encoding="utf-8")); GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(shader).decode("utf-8", errors="replace")
            GL.glDeleteShader(shader); raise RuntimeError(f"Shader compilation failed ({path.name}):\n{log}")
        return shader

    def _program(self, vertex_path, fragment_path):
        vs = self._compile(vertex_path, GL.GL_VERTEX_SHADER); fs = self._compile(fragment_path, GL.GL_FRAGMENT_SHADER)
        program = GL.glCreateProgram(); GL.glAttachShader(program, vs); GL.glAttachShader(program, fs); GL.glLinkProgram(program)
        GL.glDeleteShader(vs); GL.glDeleteShader(fs)
        if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(program).decode("utf-8", errors="replace")
            GL.glDeleteProgram(program); raise RuntimeError(f"ID shader linking failed:\n{log}")
        return program

    def capture(self, scene, gpu_cache, renderer, projection, view, scene_path=None):
        fb = self.framebuffer; fb.bind()
        GL.glDrawBuffer(GL.GL_COLOR_ATTACHMENT0)
        GL.glClearColor(*scene.background_color); GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        self.background_renderer.set_environment(scene.environment, scene_path)
        self.background_renderer.draw(self.width, self.height, scene.environment)
        for obj in scene.visible_objects():
            renderer.render(
                gpu_cache[obj.metadata["_resolved_model_path"]],
                projection, view @ object_model_matrix(obj.transform, obj.metadata),
                material=obj.metadata.get("material", {}),
                lighting=scene.lighting,
            )
        rgb = fb.read_rgb()

        GL.glDrawBuffer(GL.GL_COLOR_ATTACHMENT1)
        GL.glClearBufferuiv(GL.GL_COLOR, 0, np.array([0], dtype=np.uint32))
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glUseProgram(self.id_program)
        for name, value in (("projection", projection),):
            GL.glUniformMatrix4fv(self.id_uniforms[name], 1, GL.GL_TRUE, np.asarray(value, dtype=np.float32))
        for obj in scene.visible_objects():
            modelview = view @ object_model_matrix(obj.transform, obj.metadata)
            GL.glUniformMatrix4fv(self.id_uniforms["modelview"], 1, GL.GL_TRUE, np.asarray(modelview, dtype=np.float32))
            GL.glUniform1ui(self.id_uniforms["instance_id"], int(obj.instance_id))
            gpu_cache[obj.metadata["_resolved_model_path"]].draw()
        GL.glUseProgram(0)
        instance_ids = fb.read_instance_ids()
        depth = fb.read_depth()
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        return rgb, instance_ids, depth

    def release(self):
        self.framebuffer.release()
        self.background_renderer.release()
        if getattr(self, "id_program", 0):
            GL.glDeleteProgram(self.id_program); self.id_program = 0
