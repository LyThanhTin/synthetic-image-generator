"""TRS transforms using NumPy and column-vector convention."""
from dataclasses import dataclass, field
import numpy as np

def translation_matrix(value):
    m=np.eye(4,dtype=np.float32); m[:3,3]=np.asarray(value,dtype=np.float32); return m

def scale_matrix3(value):
    v=np.asarray(value,dtype=np.float32)
    if v.ndim==0: v=np.repeat(v,3)
    if np.any(np.abs(v)<1e-8): raise ValueError("Scale components must be non-zero")
    return np.diag([*v,1.0]).astype(np.float32)

def rotation_matrix_xyz(degrees):
    x,y,z=np.radians(np.asarray(degrees,dtype=np.float32))
    cx,sx=np.cos(x),np.sin(x); cy,sy=np.cos(y),np.sin(y); cz,sz=np.cos(z),np.sin(z)
    rx=np.array([[1,0,0,0],[0,cx,-sx,0],[0,sx,cx,0],[0,0,0,1]],dtype=np.float32)
    ry=np.array([[cy,0,sy,0],[0,1,0,0],[-sy,0,cy,0],[0,0,0,1]],dtype=np.float32)
    rz=np.array([[cz,-sz,0,0],[sz,cz,0,0],[0,0,1,0],[0,0,0,1]],dtype=np.float32)
    return rz @ ry @ rx

@dataclass
class Transform:
    position: tuple=(0.0,0.0,0.0)
    rotation: tuple=(0.0,0.0,0.0)
    scale: tuple=(1.0,1.0,1.0)
    def matrix(self):
        return translation_matrix(self.position) @ rotation_matrix_xyz(self.rotation) @ scale_matrix3(self.scale)

def object_model_matrix(transform, metadata=None):
    """Build an object matrix including optional non-destructive import normalization."""
    metadata = metadata or {}
    info = metadata.get("import_normalization", {})
    scale = float(info.get("scale", 1.0))
    center = np.asarray(info.get("center", [0.0, 0.0, 0.0]), dtype=np.float32)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        center = np.zeros(3, dtype=np.float32)
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    recenter = translation_matrix(-center)
    normalize = scale_matrix3((scale, scale, scale))
    return transform.matrix() @ normalize @ recenter
