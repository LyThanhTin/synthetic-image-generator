"""Load declarative scene descriptions from YAML."""
from pathlib import Path
import yaml
from .scene import Scene, SceneObject
from .transform import Transform

def load_scene(path):
    path=Path(path)
    raw=yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    scene_cfg=raw.get("scene",raw)
    scene=Scene(
        name=scene_cfg.get("name",path.stem),
        background_color=tuple(scene_cfg.get("background_color",[0.08,0.10,0.14,1.0])),
        camera=scene_cfg.get("camera",{"position":[0,0,6],"target":[0,0,0],"fov":45.0}),
        seed=scene_cfg.get("seed"),
        environment=scene_cfg.get("environment") or {"mode": "solid", "preset": "blue_sky", "image_path": None, "fit": "cover"},
        lighting=scene_cfg.get("lighting", {"position":[3.0,4.0,5.0], "ambient":0.55, "diffuse":0.95, "specular":0.75, "shininess":32.0}),
    )
    for item in scene_cfg.get("objects",[]):
        t=item.get("transform",{})
        obj=SceneObject(
            instance_id=int(item["instance_id"]),
            name=str(item.get("name",f"object_{item['instance_id']}")),
            category_id=int(item.get("category_id",1)),
            model_path=str(item["model"]),
            transform=Transform(
                position=tuple(t.get("position",[0,0,0])),
                rotation=tuple(t.get("rotation",[0,0,0])),
                scale=tuple(t.get("scale",[1,1,1])) if isinstance(t.get("scale",[1,1,1]),list) else (t.get("scale",1),)*3,
            ),
            visible=bool(item.get("visible",True)),
            metadata=item.get("metadata",{}),
        )
        scene.add_object(obj)
    return scene


def save_scene(scene, path):
    """Serialize an editable Scene to YAML, excluding runtime-only metadata."""
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    objects = []
    for obj in scene.objects:
        model_path = Path(obj.model_path)
        item = {
            "instance_id": int(obj.instance_id),
            "name": str(obj.name),
            "model": str(obj.model_path),
            "category_id": int(obj.category_id),
            "visible": bool(obj.visible),
            "transform": {
                "position": [float(v) for v in obj.transform.position],
                "rotation": [float(v) for v in obj.transform.rotation],
                "scale": [float(v) for v in obj.transform.scale],
            },
        }
        metadata = {
            key: value for key, value in obj.metadata.items()
            if not str(key).startswith("_")
        }
        if metadata:
            item["metadata"] = metadata
        objects.append(item)

    payload = {
        "scene": {
            "name": str(scene.name),
            "background_color": [float(v) for v in scene.background_color],
            "camera": {
                "position": [float(v) for v in scene.camera.get("position", [0, 0, 8])],
                "target": [float(v) for v in scene.camera.get("target", [0, 0, 0])],
                "fov": float(scene.camera.get("fov", 45.0)),
            },
            "lighting": {
                "position": [float(v) for v in scene.lighting.get("position", [3, 4, 5])],
                "ambient": float(scene.lighting.get("ambient", 0.55)),
                "diffuse": float(scene.lighting.get("diffuse", 0.95)),
                "specular": float(scene.lighting.get("specular", 0.75)),
                "shininess": float(scene.lighting.get("shininess", 32.0)),
            },
            "seed": scene.seed,
            "environment": dict(scene.environment or {}),
            "objects": objects,
        }
    }
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path
