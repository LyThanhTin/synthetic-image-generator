"""Seeded camera, background and lighting variation for dataset diversity."""
from copy import deepcopy
import random


def vary_scene(scene, seed, camera=True, background=True, lighting=True):
    result = deepcopy(scene)
    rng = random.Random(int(seed))
    result.seed = int(seed)
    if background:
        palettes = [
            (0.035, 0.045, 0.075, 1.0),
            (0.12, 0.14, 0.18, 1.0),
            (0.18, 0.12, 0.09, 1.0),
            (0.07, 0.16, 0.15, 1.0),
            (0.20, 0.20, 0.22, 1.0),
        ]
        result.background_color = rng.choice(palettes)
    if camera:
        base = list(result.camera.get("position", [0, 0, 8]))
        base[0] += rng.uniform(-0.8, 0.8)
        base[1] += rng.uniform(-0.45, 0.45)
        base[2] = max(2.0, base[2] + rng.uniform(-0.6, 0.9))
        result.camera["position"] = base
        result.camera["fov"] = min(65.0, max(30.0, float(result.camera.get("fov", 45.0)) + rng.uniform(-7, 7)))
    if lighting:
        light = dict(result.lighting)
        light["position"] = [rng.uniform(-4, 4), rng.uniform(2, 6), rng.uniform(2, 7)]
        light["ambient"] = rng.uniform(0.30, 0.75)
        light["diffuse"] = rng.uniform(0.65, 1.15)
        light["specular"] = rng.uniform(0.35, 0.95)
        light["shininess"] = rng.choice([8.0, 16.0, 32.0, 64.0])
        result.lighting = light
    return result
