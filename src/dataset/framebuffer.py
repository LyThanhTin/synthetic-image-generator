"""Off-screen OpenGL framebuffer for RGB, integer instance IDs and depth."""
import ctypes
import numpy as np
from OpenGL import GL


class CaptureFramebuffer:
    def __init__(self, width, height):
        self.width, self.height = int(width), int(height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Capture dimensions must be positive")
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)

        self.rgb_texture = self._texture(GL.GL_RGBA8, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.rgb_texture, 0)
        self.id_texture = self._texture(GL.GL_R32UI, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_INT)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, self.id_texture, 0)

        self.depth_texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_texture)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT32F, self.width, self.height, 0,
                        GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.depth_texture, 0)

        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            self.release()
            raise RuntimeError("Capture framebuffer is incomplete")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def _texture(self, internal_format, pixel_format, pixel_type):
        texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal_format, self.width, self.height, 0, pixel_format, pixel_type, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        return texture

    def bind(self):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.width, self.height)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)

    def read_rgb(self):
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        raw = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 4)[::-1, :, :3].copy()

    def read_instance_ids(self):
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
        raw = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_INT)
        return np.frombuffer(raw, dtype=np.uint32).reshape(self.height, self.width)[::-1, :].copy()

    def read_depth(self):
        raw = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
        return np.frombuffer(raw, dtype=np.float32).reshape(self.height, self.width)[::-1, :].copy()

    def release(self):
        for name in ("rgb_texture", "id_texture", "depth_texture"):
            value = getattr(self, name, 0)
            if value:
                GL.glDeleteTextures([value]); setattr(self, name, 0)
        if getattr(self, "fbo", 0):
            GL.glDeleteFramebuffers(1, [self.fbo]); self.fbo = 0
