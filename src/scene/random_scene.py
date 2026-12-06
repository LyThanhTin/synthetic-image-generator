"""Deterministic scene variation for repeatable synthetic data experiments."""
import random
from .scene import Scene, SceneObject
from .transform import Transform

def make_random_scene(model_paths, count=6, seed=7, area=3.0):
    if not model_paths: raise ValueError("At least one model path is required")
    if count<1: raise ValueError("count must be positive")
    rng=random.Random(seed)
    scene=Scene(name=f"Random Scene (seed={seed})",seed=seed)
    for i in range(count):
        path=model_paths[i % len(model_paths)]
        scene.add_object(SceneObject(
            instance_id=i+1, name=f"instance_{i+1}", category_id=(i % 3)+1,
            model_path=str(path),
            transform=Transform(
                position=(rng.uniform(-area,area),rng.uniform(-area*0.55,area*0.55),rng.uniform(-1.5,1.5)),
                rotation=(rng.uniform(0,360),rng.uniform(0,360),rng.uniform(0,360)),
                scale=(rng.uniform(0.35,0.8),)*3,
            ),
            metadata={"random_seed":seed},
        ))
    return scene
