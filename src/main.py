"""Application entry point: Milestone 0 GLFW/OpenGL smoke test."""

import sys
import glfw
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT, GL_VERSION, GL_RENDERER,
    glClear, glClearColor, glGetString,
)

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "Synthetic Image Generator - Milestone 0"


def create_window():
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed. Check the graphics driver.")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    if sys.platform == "darwin":
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)

    window = glfw.create_window(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Could not create an OpenGL 3.3 Core window.")

    glfw.make_context_current(window)
    glfw.swap_interval(1)
    return window


def main():
    window = create_window()
    try:
        version = glGetString(GL_VERSION)
        renderer = glGetString(GL_RENDERER)
        print("=== Synthetic Image Generator ===")
        print(f"OpenGL version: {version.decode() if version else 'Unknown'}")
        print(f"Renderer: {renderer.decode() if renderer else 'Unknown'}")

        glClearColor(0.08, 0.10, 0.14, 1.0)
        while not glfw.window_should_close(window):
            glfw.poll_events()
            glClear(GL_COLOR_BUFFER_BIT)
            glfw.swap_buffers(window)
    finally:
        glfw.destroy_window(window)
        glfw.terminate()
        print("Application closed.")


if __name__ == "__main__":
    main()
