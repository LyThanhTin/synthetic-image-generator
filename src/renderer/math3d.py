"""Small NumPy-based matrix helpers (column-vector OpenGL convention)."""
import numpy as np


def perspective(fov_degrees: float, aspect: float, near: float, far: float) -> np.ndarray:
    if aspect <= 0 or near <= 0 or far <= near:
        raise ValueError("Invalid perspective projection parameters")
    f = 1.0 / np.tan(np.radians(fov_degrees) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    forward = target - eye
    forward /= max(np.linalg.norm(forward), 1e-8)
    side = np.cross(forward, up)
    side /= max(np.linalg.norm(side), 1e-8)
    true_up = np.cross(side, forward)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = side
    m[1, :3] = true_up
    m[2, :3] = -forward
    m[0, 3] = -np.dot(side, eye)
    m[1, 3] = -np.dot(true_up, eye)
    m[2, 3] = np.dot(forward, eye)
    return m


def rotation_y(angle_degrees: float) -> np.ndarray:
    a = np.radians(angle_degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float32)


def rotation_x(angle_degrees: float) -> np.ndarray:
    a = np.radians(angle_degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float32)


def scale_matrix(scale: float) -> np.ndarray:
    return np.diag([scale, scale, scale, 1.0]).astype(np.float32)
