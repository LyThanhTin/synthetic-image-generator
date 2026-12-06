"""Pure helpers for scene environment background configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESETS = ("blue_sky", "cloudy_sky", "sunset", "mountain", "space", "studio")


def resolve_image_path(environment, scene_path=None):
    env = environment or {}
    preset = str(env.get("preset", "blue_sky"))
    raw = env.get("image_path")
    if raw:
        path = Path(raw).expanduser()
        if path.is_absolute():
            return path.resolve()
        if scene_path:
            candidate = (Path(scene_path).resolve().parent / path).resolve()
            if candidate.exists():
                return candidate
        return (ROOT / path).resolve()
    if preset not in PRESETS:
        preset = "blue_sky"
    return (ROOT / "assets" / "backgrounds" / f"{preset}.png").resolve()
