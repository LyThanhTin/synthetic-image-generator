"""Scene data model: reusable assets are distinct from placed object instances."""
from dataclasses import dataclass, field
from .transform import Transform

@dataclass
class SceneObject:
    instance_id: int
    name: str
    category_id: int
    model_path: str
    transform: Transform=field(default_factory=Transform)
    visible: bool=True
    metadata: dict=field(default_factory=dict)

@dataclass
class Scene:
    name: str="Untitled Scene"
    background_color: tuple=(0.08,0.10,0.14,1.0)
    objects: list=field(default_factory=list)
    camera: dict=field(default_factory=lambda: {"position":[0,0,6],"target":[0,0,0],"fov":45.0})
    seed: int|None=None
    lighting: dict=field(default_factory=lambda: {"position":[3.0,4.0,5.0], "ambient":0.55, "diffuse":0.95, "specular":0.75, "shininess":32.0})
    environment: dict=field(default_factory=lambda: {"mode": "solid", "preset": "blue_sky", "image_path": None, "fit": "cover"})

    def add_object(self, obj):
        if any(existing.instance_id==obj.instance_id for existing in self.objects):
            raise ValueError(f"Duplicate instance_id: {obj.instance_id}")
        self.objects.append(obj)

    def visible_objects(self):
        return [obj for obj in self.objects if obj.visible]
