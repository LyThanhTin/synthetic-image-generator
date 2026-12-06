"""Interactive GLFW/OpenGL scene editor built only on assignment-approved libraries."""
from pathlib import Path
import copy
import math
import re
import numpy as np
import glfw
from OpenGL import GL

from src.assets.loaders import load_obj, load_ply
from src.assets.normalization import normalization_for_mesh
from src.dataset.capture import SceneCapture
from src.dataset.exporter import export_sample
from src.renderer.gpu_mesh import GPUMesh
from src.renderer.math3d import look_at, perspective
from src.renderer.renderer import Renderer
from src.renderer.background import BackgroundRenderer, PRESETS
from src.scene import SceneObject, Transform, load_scene, save_scene, object_model_matrix
from src.editor.overlay import EditorOverlay
from src.editor import native_dialog
from src.editor.gizmo import TranslateGizmo, pick_axis, pick_rotation_ring, project_world, drag_axis_delta, screen_angle

ROOT = Path(__file__).resolve().parents[2]
NEAR, FAR = 0.1, 100.0
EXPORT_SIZE = (640, 360)


def _load_mesh(path):
    suffix = path.suffix.lower()
    if suffix == ".obj":
        return load_obj(path)
    if suffix == ".ply":
        return load_ply(path)
    raise ValueError("Only .obj and .ply files are supported.")


def _safe_name(path):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_") or "object"


class SceneEditor:
    """Single-window editor: mouse camera, keyboard object/light controls, drag-drop import."""

    def __init__(self, scene_path="config/demo_scene.yaml", width=1440, height=900):
        self.scene = load_scene(ROOT / scene_path if not Path(scene_path).is_absolute() else scene_path)
        self.width, self.height = width, height
        self.window = None
        self.renderer = None
        self.background_renderer = None
        self.capture = None
        self.gpu_cache = {}
        self.normalize_imports = True
        self.selected_index = 0
        self.drag_button = None
        self.last_cursor = None
        self.pitch, self.yaw, self.distance = self._camera_angles()
        self.target = list(self.scene.camera.get("target", [0.0, 0.0, 0.0]))
        self.status = "Ready"
        self.overlay = None
        self.gizmo = None
        self.gizmo_enabled = True
        self.gizmo_mode = "translate"
        self.gizmo_drag = None
        self.undo_stack = []
        self.redo_stack = []
        self.history_limit = 50
        self.rename_buffer = None
        self.ui_mode = "scene"
        self.render_preview_mode = "lit"
        self.gen_config = {"random_mode": False, "scene_path": "config/demo_scene.yaml", "model_paths": [],
                           "count": 8, "samples": 20, "width": 640, "height": 480,
                           "seed": 42, "vary": True, "output": "data/generated"}
        self.current_scene_path = str((ROOT / scene_path).resolve()) if not Path(scene_path).is_absolute() else str(Path(scene_path).resolve())
        self.preview_scene = None
        self.preview_source_signature = None
        self.preview_pitch, self.preview_yaw, self.preview_distance = -12.0, 20.0, 8.0
        self.preview_target = [0.0, 0.0, 0.0]
        self._frame_projection = None
        self._frame_view = None
        self._frame_view_width = 0
        self._frame_height = 0
        # GPU resources must be created only after run() has made a GLFW context current.

    def _camera_angles(self):
        pos = self.scene.camera.get("position", [0.0, 0.0, 8.0])
        target = self.scene.camera.get("target", [0.0, 0.0, 0.0])
        dx, dy, dz = [float(pos[i]) - float(target[i]) for i in range(3)]
        distance = max(math.sqrt(dx*dx + dy*dy + dz*dz), 0.5)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, dy / distance))))
        yaw = math.degrees(math.atan2(dx, dz))
        return pitch, yaw, distance

    def _camera_position(self):
        p = math.radians(self.pitch)
        y = math.radians(self.yaw)
        return (
            self.target[0] + self.distance * math.cos(p) * math.sin(y),
            self.target[1] + self.distance * math.sin(p),
            self.target[2] + self.distance * math.cos(p) * math.cos(y),
        )

    def _camera_matrices(self, width, height):
        self.scene.camera["position"] = list(self._camera_position())
        self.scene.camera["target"] = list(self.target)
        return (
            perspective(float(self.scene.camera.get("fov", 45.0)), width / max(height, 1), NEAR, FAR),
            look_at(self._camera_position(), self.target),
        )

    def _resolve_path(self, model_path):
        path = Path(model_path)
        if not path.is_absolute():
            path = ROOT / path
        return path.resolve()

    def _resolve_scene_model_path(self, model_path, scene_file):
        path = Path(model_path).expanduser()
        if path.is_absolute():
            return path.resolve()
        scene_relative = (Path(scene_file).resolve().parent / path).resolve()
        if scene_relative.exists():
            return scene_relative
        return (ROOT / path).resolve()

    def _ensure_gpu_mesh(self, path, texture_override=None):
        path = Path(path).resolve()
        override = Path(texture_override).resolve() if texture_override else None
        key = str(path) if override is None else f"{path}::texture_override::{override}"
        if key not in self.gpu_cache:
            mesh_data = _load_mesh(path)
            if override is not None:
                if not override.exists():
                    raise FileNotFoundError(f"Texture file not found: {override}")
                def apply_override(data):
                    if data.submeshes:
                        for child in data.submeshes:
                            apply_override(child)
                    elif data.texcoords is not None and len(data.texcoords):
                        data.texture_path = str(override)
                    else:
                        raise ValueError(
                            f"Cannot apply a 2D texture to '{path.name}': "
                            "this mesh has no per-vertex UV coordinates. "
                            "Use a PLY file containing u/v, s/t, or texture_u/texture_v properties."
                        )
                apply_override(mesh_data)
            self.gpu_cache[key] = GPUMesh(mesh_data)
        return key

    def _load_scene_assets(self):
        for obj in self.scene.objects:
            path = self._resolve_path(obj.model_path)
            if not path.exists():
                raise FileNotFoundError(path)
            key = self._ensure_gpu_mesh(path, obj.metadata.get("texture_override_path"))
            obj.metadata["_resolved_model_path"] = key
            # Keep project-relative paths portable where possible.
            try:
                obj.model_path = path.relative_to(ROOT).as_posix()
            except ValueError:
                obj.model_path = str(path)

    def _prepare_scene_assets(self, scene, scene_file=None):
        for obj in scene.objects:
            path = self._resolve_scene_model_path(obj.model_path, scene_file) if scene_file else self._resolve_path(obj.model_path)
            if not path.exists():
                raise FileNotFoundError(f"Model for '{obj.name}' was not found: {path}")
            key = self._ensure_gpu_mesh(path, obj.metadata.get("texture_override_path"))
            obj.metadata["_resolved_model_path"] = key
            try:
                obj.model_path = path.relative_to(ROOT).as_posix()
            except ValueError:
                obj.model_path = str(path)
        return scene

    def _load_scene_assets(self):
        self._prepare_scene_assets(self.scene, self.current_scene_path)

    def _build_generation_preview(self, force=False):
        cfg = self.gen_config
        signature = (cfg["random_mode"], cfg["scene_path"], tuple(cfg["model_paths"]),
                     cfg["count"], cfg["seed"])
        if not force and signature == self.preview_source_signature and self.preview_scene is not None:
            return
        if cfg["random_mode"]:
            if not cfg["model_paths"]:
                self.preview_scene = None
                self.preview_source_signature = signature
                return
            from src.scene.random_scene import make_random_scene
            preview = make_random_scene(cfg["model_paths"], count=cfg["count"], seed=cfg["seed"])
            preview.name = f"Random Preview (seed={cfg['seed']})"
            self.preview_scene = self._prepare_scene_assets(preview)
        else:
            scene_path = Path(cfg["scene_path"])
            if not scene_path.is_absolute():
                scene_path = (ROOT / scene_path).resolve()
            if not scene_path.exists():
                self.preview_scene = None
                self.preview_source_signature = signature
                return
            preview = load_scene(scene_path)
            self.preview_scene = self._prepare_scene_assets(preview, scene_path)
        self.preview_pitch, self.preview_yaw, self.preview_distance = self._camera_angles_for(
            self.preview_scene.camera)
        self.preview_target = list(self.preview_scene.camera.get("target", [0.0, 0.0, 0.0]))
        self.preview_source_signature = signature

    def _camera_angles_for(self, camera):
        pos = camera.get("position", [0.0, 0.0, 8.0])
        target = camera.get("target", [0.0, 0.0, 0.0])
        dx, dy, dz = [float(pos[i]) - float(target[i]) for i in range(3)]
        distance = max(math.sqrt(dx*dx + dy*dy + dz*dz), 0.5)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, dy / distance))))
        yaw = math.degrees(math.atan2(dx, dz))
        return pitch, yaw, distance

    def _preview_camera_position(self):
        p, y = math.radians(self.preview_pitch), math.radians(self.preview_yaw)
        return (self.preview_target[0] + self.preview_distance * math.cos(p) * math.sin(y),
                self.preview_target[1] + self.preview_distance * math.sin(p),
                self.preview_target[2] + self.preview_distance * math.cos(p) * math.cos(y))

    def _open_scene_yaml(self):
        path = native_dialog.open_file("Open editable scene YAML")
        if not path:
            self._set_status("Open YAML cancelled")
            return
        try:
            candidate = load_scene(path)
            self._prepare_scene_assets(candidate, path)
            self.scene = candidate
            self.current_scene_path = str(Path(path).resolve())
            self.selected_index = 0
            self.pitch, self.yaw, self.distance = self._camera_angles()
            self.target = list(self.scene.camera.get("target", [0.0, 0.0, 0.0]))
            self.undo_stack.clear()
            self.redo_stack.clear()
            self._set_status(f"Opened {Path(path).name} | {len(self.scene.objects)} objects")
        except Exception as exc:
            self._set_status(f"Open YAML failed: {exc}")
            print(f"[open yaml error] {exc}")

    def _save_scene_as(self):
        path = native_dialog.save_file("Save editable scene as", Path(self.current_scene_path).name)
        if not path:
            self._set_status("Save As cancelled")
            return
        try:
            save_scene(self.scene, path)
            self.current_scene_path = str(Path(path).resolve())
            self._set_status(f"Saved scene: {Path(path).name}")
        except Exception as exc:
            self._set_status(f"Save As failed: {exc}")

    def _selected(self):
        if not self.scene.objects:
            return None
        self.selected_index %= len(self.scene.objects)
        return self.scene.objects[self.selected_index]

    def _set_status(self, message):
        self.status = message
        if self.window:
            glfw.set_window_title(self.window, f"Synthetic Image Generator | {message}")
        self._refresh_overlay()

    def _refresh_overlay(self):
        if self.overlay is not None:
            gen = dict(self.gen_config)
            gen["preview_name"] = self.preview_scene.name if self.preview_scene else "No preview loaded"
            gen["preview_count"] = len(self.preview_scene.objects) if self.preview_scene else 0
            self.overlay.refresh(self.scene.objects, self.selected_index, self.scene.lighting, self.status,
                                 self.scene.camera, self.scene.background_color, self.ui_mode, gen, self.render_preview_mode, self.scene.environment, self.normalize_imports)

    def _snapshot(self):
        return {
            "objects": copy.deepcopy(self.scene.objects),
            "lighting": copy.deepcopy(self.scene.lighting),
            "camera": copy.deepcopy(self.scene.camera),
            "background": copy.deepcopy(self.scene.background_color),
            "environment": copy.deepcopy(self.scene.environment),
            "selected_index": self.selected_index,
        }

    def _push_undo(self):
        self.undo_stack.append(self._snapshot())
        if len(self.undo_stack) > self.history_limit:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _restore_snapshot(self, state):
        self.scene.objects = copy.deepcopy(state["objects"])
        self.scene.lighting = copy.deepcopy(state["lighting"])
        self.scene.camera = copy.deepcopy(state["camera"])
        self.scene.background_color = tuple(state["background"])
        self.scene.environment = copy.deepcopy(state.get("environment", {"mode":"solid","preset":"blue_sky","image_path":None,"fit":"cover"}))
        self.selected_index = min(int(state.get("selected_index", self.selected_index)), max(0, len(self.scene.objects)-1))
        self._refresh_overlay()

    def undo(self):
        if not self.undo_stack:
            self._set_status("Nothing to undo")
            return
        self.redo_stack.append(self._snapshot())
        self._restore_snapshot(self.undo_stack.pop())
        self._set_status("Undo")

    def redo(self):
        if not self.redo_stack:
            self._set_status("Nothing to redo")
            return
        self.undo_stack.append(self._snapshot())
        self._restore_snapshot(self.redo_stack.pop())
        self._set_status("Redo")

    def _handle_ui_action(self, action):
        if not action:
            return False
        kind = action[0]
        if kind in {"visibility", "delete", "transform", "scale", "light", "material_color", "material_pattern", "pattern_scale", "camera_fov", "background_cycle", "background_mode_cycle", "background_preset_cycle", "background_fit_cycle", "background_import", "reset_transform"}:
            self._push_undo()
        if kind == "select":
            self.selected_index = action[1]
            if self.overlay is not None:
                if self.selected_index < self.overlay.scroll_offset:
                    self.overlay.scroll_offset = self.selected_index
                elif self.selected_index >= self.overlay.scroll_offset + 8:
                    self.overlay.scroll_offset = self.selected_index - 7
            obj = self._selected()
            self._set_status(f"Selected {obj.name} (instance {obj.instance_id})")
        elif kind == "visibility":
            obj = self.scene.objects[action[1]]
            obj.visible = not obj.visible
            self._set_status(f"{obj.name}: {'visible' if obj.visible else 'hidden'}")
        elif kind == "delete":
            obj = self._selected()
            if obj:
                self.scene.objects.remove(obj)
                self.selected_index = max(0, min(self.selected_index, len(self.scene.objects)-1))
                self._set_status(f"Deleted {obj.name}")
        elif kind == "transform":
            obj = self._selected()
            if obj:
                _, component, axis, delta = action
                current = list(getattr(obj.transform, component))
                current[axis] += delta
                setattr(obj.transform, component, tuple(current))
                self._set_status(f"Updated {obj.name} {component}")
        elif kind == "scale":
            obj = self._selected()
            if obj:
                delta = action[1]
                obj.transform.scale = tuple(max(0.05, value + delta) for value in obj.transform.scale)
                self._set_status(f"Scaled {obj.name}")
        elif kind == "light":
            _, key, delta = action
            self.scene.lighting[key] = max(0.0, min(2.0, float(self.scene.lighting.get(key, 0.0)) + delta))
            self._set_status(f"Lighting {key}: {self.scene.lighting[key]:.2f}")
        elif kind == "material_color":
            obj = self._selected()
            if obj:
                _, channel, delta = action
                material = obj.metadata.setdefault("material", {})
                color = list(material.get("color", [1.0, 1.0, 1.0]))
                while len(color) < 3:
                    color.append(1.0)
                color[channel] = max(0.0, min(1.0, float(color[channel]) + delta))
                material["color"] = color[:3]
                self._set_status(f"Updated {obj.name} material color")
        elif kind == "material_pattern":
            obj = self._selected()
            if obj:
                material = obj.metadata.setdefault("material", {})
                patterns = ("solid", "checker", "stripes")
                current = str(material.get("pattern", "solid"))
                material["pattern"] = patterns[(patterns.index(current) + 1) % len(patterns)] if current in patterns else "solid"
                self._set_status(f"Material pattern: {material['pattern']}")
        elif kind == "pattern_scale":
            obj = self._selected()
            if obj:
                _, delta = action
                material = obj.metadata.setdefault("material", {})
                material["pattern_scale"] = max(0.5, min(20.0, float(material.get("pattern_scale", 4.0)) + delta))
                self._set_status(f"Pattern scale: {material['pattern_scale']:.1f}")
        elif kind == "preview_mode":
            self.render_preview_mode = "texture" if self.render_preview_mode == "lit" else "lit"
            self._set_status("Render preview: " + ("Texture Preview (unlit)" if self.render_preview_mode == "texture" else "Lit Preview (Phong)"))
        elif kind == "camera_fov":
            _, delta = action
            self.scene.camera["fov"] = max(20.0, min(90.0, float(self.scene.camera.get("fov", 45.0)) + delta))
            self._set_status(f"Camera FOV: {self.scene.camera['fov']:.1f} degrees")
        elif kind == "background_cycle":
            presets = ((0.055, 0.075, 0.11, 1.0), (0.16, 0.18, 0.22, 1.0), (0.32, 0.34, 0.38, 1.0), (0.025, 0.025, 0.04, 1.0))
            current = tuple(round(float(v), 3) for v in self.scene.background_color)
            index = next((i for i, preset in enumerate(presets) if tuple(round(v, 3) for v in preset) == current), -1)
            self.scene.background_color = presets[(index + 1) % len(presets)]
            self._set_status("Changed solid background color")
        elif kind == "background_mode_cycle":
            env = self.scene.environment
            env["mode"] = "image" if env.get("mode", "solid") == "solid" else "solid"
            if env["mode"] == "image" and not env.get("image_path") and env.get("preset") not in PRESETS:
                env["preset"] = "blue_sky"
            self._set_status(f"Background mode: {env['mode'].upper()}")
        elif kind == "background_preset_cycle":
            env = self.scene.environment
            current = env.get("preset", "blue_sky")
            index = PRESETS.index(current) if current in PRESETS else -1
            env.update({"mode": "image", "preset": PRESETS[(index + 1) % len(PRESETS)], "image_path": None})
            self._set_status(f"Environment: {env['preset'].replace('_', ' ').title()}")
        elif kind == "background_fit_cycle":
            env = self.scene.environment
            env["fit"] = "stretch" if env.get("fit", "cover") == "cover" else "cover"
            self._set_status(f"Background fit: {env['fit'].upper()}")
        elif kind == "background_import":
            path = native_dialog.open_file(
                "Import environment background image",
                "Background images\0*.png;*.jpg;*.jpeg;*.bmp;*.tga\0All files\0*.*\0\0",
            )
            if path:
                try:
                    from PIL import Image
                    with Image.open(path) as image:
                        image.verify()
                    self.scene.environment.update({"mode": "image", "preset": "custom", "image_path": str(Path(path).resolve())})
                    self._set_status(f"Environment image loaded: {Path(path).name}")
                except Exception as exc:
                    self._set_status(f"Background import failed: {exc}")
        elif kind == "hierarchy_scroll":
            _, delta = action
            max_offset = max(0, len(self.scene.objects) - 7)
            self.overlay.scroll_offset = max(0, min(max_offset, self.overlay.scroll_offset + delta))
            self._refresh_overlay()
        elif kind == "save":
            self.save()
        elif kind == "open_yaml":
            self._open_scene_yaml()
        elif kind == "save_as":
            self._save_scene_as()
        elif kind == "preview_refresh":
            try:
                self._build_generation_preview(force=True)
                self._set_status("Preview regenerated")
            except Exception as exc:
                self.preview_scene = None
                self._set_status(f"Preview failed: {exc}")
        elif kind == "preview_reset":
            if self.preview_scene is not None:
                self.preview_pitch, self.preview_yaw, self.preview_distance = self._camera_angles_for(self.preview_scene.camera)
                self.preview_target = list(self.preview_scene.camera.get("target", [0.0, 0.0, 0.0]))
            self._set_status("Preview camera reset")
        elif kind == "export":
            self.export()
        elif kind == "mode":
            self.ui_mode = action[1]
            if self.ui_mode == "generate":
                try: self._build_generation_preview(force=True)
                except Exception as exc: self.preview_scene = None; self.status = f"Preview failed: {exc}"
            self._set_status("Scene editing mode" if self.ui_mode == "scene" else "Dataset generation mode")
        elif kind == "import":
            paths = native_dialog.open_files()
            if paths: self._import_dropped(self.window, paths)
            else: self._set_status("Import cancelled or native picker unavailable; drag-and-drop still works")
        elif kind == "normalize_toggle":
            self.normalize_imports = not self.normalize_imports
            self._set_status("Import normalization: " + ("AUTO (target 2.0 units)" if self.normalize_imports else "KEEP ORIGINAL SIZE"))
            self._refresh_overlay()
        elif kind == "import_texture":
            self._import_texture_for_selected()
        elif kind == "duplicate":
            self._duplicate_selected()
        elif kind == "rename":
            self._begin_rename()
        elif kind == "reset_transform":
            self._reset_selected_transform()
        elif kind == "gen_source":
            self.gen_config["random_mode"] = action[1] == "random"
            self.preview_source_signature = None
            try: self._build_generation_preview(force=True)
            except Exception as exc: self.preview_scene = None; self.status = f"Preview failed: {exc}"
            self._set_status("Random model source selected" if self.gen_config["random_mode"] else "YAML scene source selected")
        elif kind == "browse_scene":
            path = native_dialog.open_file()
            if path:
                self.gen_config["scene_path"] = str(Path(path).resolve())
                self.preview_source_signature = None
                try: self._build_generation_preview(force=True); self._set_status(f"Preview loaded: {Path(path).name}")
                except Exception as exc: self.preview_scene = None; self._set_status(f"Preview failed: {exc}")
        elif kind == "browse_models":
            paths = native_dialog.open_files()
            if paths:
                valid = [str(Path(p).resolve()) for p in paths if Path(p).suffix.lower() in (".obj", ".ply")]
                self.gen_config["model_paths"] = list(dict.fromkeys(self.gen_config["model_paths"] + valid))
                self.preview_source_signature = None
                try: self._build_generation_preview(force=True); self._set_status(f"Added {len(valid)} model(s); preview ready")
                except Exception as exc: self.preview_scene = None; self._set_status(f"Preview failed: {exc}")
        elif kind == "browse_output":
            path = native_dialog.select_folder()
            if path: self.gen_config["output"] = path; self._set_status(f"Output: {path}")
        elif kind == "gen_value":
            _, key, delta = action
            limits = {"count": (1, 100), "samples": (1, 10000), "width": (160, 1920), "height": (120, 1080), "seed": (0, 999999)}
            lo, hi = limits[key]
            step = 160 if key == "width" else 120 if key == "height" else 1
            self.gen_config[key] = max(lo, min(hi, int(self.gen_config[key]) + delta * step))
            if key in ("count", "seed"):
                self.preview_source_signature = None
                try: self._build_generation_preview(force=True)
                except Exception as exc: self.preview_scene = None; self.status = f"Preview failed: {exc}"
            self._set_status(f"{key.title()}: {self.gen_config[key]}")
        elif kind == "gen_toggle":
            key = action[1]; self.gen_config[key] = not self.gen_config[key]
            self._set_status(f"Variation {'enabled' if self.gen_config[key] else 'disabled'}")
        elif kind == "generate":
            self._run_generation()
        return True

    def _generation_progress(self, completed, total, sample_name):
        self._set_status(f"Generating dataset: {completed}/{total} | {sample_name}")
        if self.window and self.overlay:
            glfw.poll_events()
            width, height = glfw.get_framebuffer_size(self.window)
            if width > 0 and height > 0:
                GL.glViewport(0, 0, width, height)
                self.overlay.draw(width, height)
                glfw.swap_buffers(self.window)

    def _run_generation(self):
        cfg = self.gen_config
        if cfg["random_mode"] and not cfg["model_paths"]:
            self._set_status("Select at least one OBJ/PLY model first")
            return
        scene_path = None if cfg["random_mode"] else cfg["scene_path"]
        if scene_path and not Path(scene_path).exists() and not (ROOT / scene_path).exists():
            self._set_status(f"Scene file not found: {scene_path}")
            return
        try:
            from src.dataset.generator import generate_dataset
            self._set_status("Generating dataset... please wait")
            self._refresh_overlay()
            output = generate_dataset(scene_path=scene_path, output=cfg["output"], samples=cfg["samples"],
                width=cfg["width"], height=cfg["height"], seed=cfg["seed"], count=cfg["count"],
                vary=cfg["vary"], model_paths=cfg["model_paths"] or None, window=self.window,
                progress_callback=self._generation_progress)
            self._set_status(f"Generation complete: {output}")
        except Exception as exc:
            self._set_status(f"Generation failed: {exc}")
            print(f"[generation error] {exc}")

    def _import_dropped(self, _window, paths):
        for raw_path in paths:
            path = Path(raw_path).expanduser().resolve()
            if path.suffix.lower() not in (".obj", ".ply"):
                self._set_status(f"Skipped unsupported file: {path.name}")
                continue
            try:
                self._push_undo()
                mesh_data = _load_mesh(path)
                normalization_scale, normalization_center = (
                    normalization_for_mesh(mesh_data) if self.normalize_imports
                    else (1.0, [0.0, 0.0, 0.0])
                )
                key = self._ensure_gpu_mesh(path)
                instance_id = max((o.instance_id for o in self.scene.objects), default=0) + 1
                name = _safe_name(path)
                # Re-importing the same model/class reuses its semantic category ID,
                # while each placed copy still receives a unique instance ID.
                existing_category = next(
                    (o.category_id for o in self.scene.objects
                     if str(o.metadata.get("category_name", "")).lower() == name.lower()),
                    None,
                )
                category_id = existing_category if existing_category is not None else (
                    max((o.category_id for o in self.scene.objects), default=0) + 1
                )
                try:
                    model_ref = path.relative_to(ROOT).as_posix()
                except ValueError:
                    model_ref = str(path)
                obj = SceneObject(
                    instance_id=instance_id,
                    name=name,
                    category_id=category_id,
                    model_path=model_ref,
                    transform=Transform(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)),
                    metadata={
                        "category_name": name,
                        "material": {"color": [0.75, 0.78, 0.86]},
                        "import_normalization": {
                            "mode": "auto" if self.normalize_imports else "original",
                            "scale": normalization_scale,
                            "center": normalization_center,
                            "target_size": 2.0,
                        },
                    },
                )
                obj.metadata["_resolved_model_path"] = key
                self.scene.add_object(obj)
                self.selected_index = len(self.scene.objects) - 1
                if self.overlay is not None and self.selected_index >= self.overlay.scroll_offset + 8:
                    self.overlay.scroll_offset = self.selected_index - 7
                mode_label = "auto-normalized" if self.normalize_imports else "original size"
                self._set_status(f"Imported {path.name} ({mode_label}) | class={name}, category_id={category_id}")
            except Exception as exc:
                self._set_status(f"Import failed: {exc}")

    def _import_texture_for_selected(self):
        obj = self._selected()
        if obj is None:
            self._set_status("Select a model before importing a texture")
            return
        path = native_dialog.open_file(
            "Import diffuse texture for selected model",
            "Image textures\0*.png;*.jpg;*.jpeg;*.bmp;*.tga\0All files\0*.*\0\0",
        )
        if not path:
            self._set_status("Texture import cancelled")
            return
        texture_path = Path(path).expanduser().resolve()
        previous_override = obj.metadata.get("texture_override_path")
        try:
            # Validate the image before changing the scene.
            from PIL import Image
            with Image.open(texture_path) as image:
                image.verify()
            model_path = self._resolve_path(obj.model_path)
            key = self._ensure_gpu_mesh(model_path, texture_path)
            self._push_undo()
            obj.metadata["texture_override_path"] = str(texture_path)
            obj.metadata["_resolved_model_path"] = key
            self._set_status(f"Texture assigned to {obj.name}: {texture_path.name}")
        except Exception as exc:
            if previous_override:
                obj.metadata["texture_override_path"] = previous_override
            else:
                obj.metadata.pop("texture_override_path", None)
            self._set_status(f"Texture import failed: {exc}")

    def _duplicate_selected(self):
        source = self._selected()
        if source is None:
            self._set_status("No object selected")
            return
        self._push_undo()
        instance_id = max((obj.instance_id for obj in self.scene.objects), default=0) + 1
        clone = copy.deepcopy(source)
        clone.instance_id = instance_id
        clone.name = f"{source.name}_copy"
        clone.transform.position = (
            float(source.transform.position[0]) + 1.0,
            float(source.transform.position[1]),
            float(source.transform.position[2]),
        )
        clone.metadata = copy.deepcopy(source.metadata)
        self.scene.add_object(clone)
        self.selected_index = len(self.scene.objects) - 1
        if self.overlay is not None and self.selected_index >= self.overlay.scroll_offset + 8:
            self.overlay.scroll_offset = self.selected_index - 7
        self._set_status(f"Duplicated {source.name} as {clone.name}")

    def _reset_selected_transform(self):
        obj = self._selected()
        if obj is None:
            return
        self._push_undo()
        obj.transform = Transform()
        self._set_status(f"Reset transform: {obj.name}")

    def _focus_selected(self):
        obj = self._selected()
        if obj is None:
            return
        self.target = [float(v) for v in obj.transform.position]
        self._set_status(f"Focused camera on {obj.name}")

    def _begin_rename(self):
        obj = self._selected()
        if obj is None:
            return
        self.rename_buffer = ""
        self._set_status(f"Rename {obj.name}: type a name, Enter=save, Esc=cancel")

    def _char_callback(self, _window, codepoint):
        if self.rename_buffer is None:
            return
        if 32 <= codepoint <= 126 and len(self.rename_buffer) < 40:
            self.rename_buffer += chr(codepoint)
            self._set_status(f"Rename: {self.rename_buffer}")

    def _key_callback(self, window, key, _scancode, action, mods):
        if action != glfw.PRESS and action != glfw.REPEAT:
            return
        if self.rename_buffer is not None:
            if key == glfw.KEY_ENTER:
                name = self.rename_buffer.strip()
                self.rename_buffer = None
                if name:
                    self._push_undo()
                    obj = self._selected()
                    if obj:
                        obj.name = name
                        self._set_status(f"Renamed object to {name}")
                else:
                    self._set_status("Rename cancelled: empty name")
                return
            if key == glfw.KEY_BACKSPACE:
                self.rename_buffer = self.rename_buffer[:-1]
                self._set_status(f"Rename: {self.rename_buffer}")
                return
            if key == glfw.KEY_ESCAPE:
                self.rename_buffer = None
                self._set_status("Rename cancelled")
                return
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
            return
        if key == glfw.KEY_Z and (mods & glfw.MOD_CONTROL):
            self.undo(); return
        if key == glfw.KEY_Y and (mods & glfw.MOD_CONTROL):
            self.redo(); return
        if action == glfw.PRESS and key == glfw.KEY_F2:
            self._begin_rename(); return
        if action == glfw.PRESS and key == glfw.KEY_D and (mods & glfw.MOD_SHIFT):
            self._duplicate_selected(); return
        if action == glfw.PRESS and key == glfw.KEY_F:
            self._focus_selected(); return
        if action == glfw.PRESS and key == glfw.KEY_BACKSPACE:
            self._reset_selected_transform(); return
        mutating = {glfw.KEY_DELETE, glfw.KEY_V, glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET,
                    glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_UP, glfw.KEY_DOWN,
                    glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN, glfw.KEY_Q, glfw.KEY_T,
                    glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4, glfw.KEY_5, glfw.KEY_6,
                    glfw.KEY_A, glfw.KEY_D, glfw.KEY_W, glfw.KEY_X, glfw.KEY_Z, glfw.KEY_C}
        if action == glfw.PRESS and key in mutating:
            self._push_undo()
        obj = self._selected()
        step = 0.1
        rotate_step = 5.0
        scale_step = 0.05

        if key == glfw.KEY_TAB and action == glfw.PRESS:
            if self.scene.objects:
                self.selected_index = (self.selected_index + 1) % len(self.scene.objects)
                obj = self._selected()
                if self.overlay is not None:
                    if self.selected_index < self.overlay.scroll_offset:
                        self.overlay.scroll_offset = self.selected_index
                    elif self.selected_index >= self.overlay.scroll_offset + 8:
                        self.overlay.scroll_offset = self.selected_index - 7
                self._set_status(f"Selected {obj.name} (ID {obj.instance_id})")
        elif key == glfw.KEY_DELETE and obj:
            self.scene.objects.remove(obj)
            self.selected_index = max(0, min(self.selected_index, len(self.scene.objects)-1))
            self._set_status("Selected object deleted")
        elif key == glfw.KEY_V and obj:
            obj.visible = not obj.visible
            self._set_status(f"{obj.name}: {'visible' if obj.visible else 'hidden'}")
        elif key == glfw.KEY_S and (mods & glfw.MOD_CONTROL):
            self.save()
        elif key == glfw.KEY_E:
            self.export()
        elif key == glfw.KEY_F5:
            self.save()
            self.export()
        elif key == glfw.KEY_G:
            self.gizmo_enabled = not self.gizmo_enabled
            self._set_status(f"Gizmo {'ON' if self.gizmo_enabled else 'OFF'}")
        elif key == glfw.KEY_7:
            self.gizmo_mode = "translate"; self._set_status("Gizmo mode: Translate")
        elif key == glfw.KEY_8:
            self.gizmo_mode = "rotate"; self._set_status("Gizmo mode: Rotate")
        elif key == glfw.KEY_9:
            self.gizmo_mode = "scale"; self._set_status("Gizmo mode: Scale")
        elif key == glfw.KEY_R:
            self.gizmo_mode = "rotate"; self._set_status("Gizmo mode: Rotate")
        elif key == glfw.KEY_HOME:
            self.pitch, self.yaw, self.distance = -12.0, 20.0, 8.0
            self.target = [0.0, 0.0, 0.0]
            self._set_status("Camera reset")
        elif key == glfw.KEY_LEFT_BRACKET and obj:
            obj.transform.scale = tuple(max(0.05, v-scale_step) for v in obj.transform.scale)
        elif key == glfw.KEY_RIGHT_BRACKET and obj:
            obj.transform.scale = tuple(v+scale_step for v in obj.transform.scale)
        elif key == glfw.KEY_LEFT and obj:
            obj.transform.position = (obj.transform.position[0]-step, *obj.transform.position[1:])
        elif key == glfw.KEY_RIGHT and obj:
            obj.transform.position = (obj.transform.position[0]+step, *obj.transform.position[1:])
        elif key == glfw.KEY_UP and obj:
            obj.transform.position = (*obj.transform.position[:2], obj.transform.position[2]-step)
        elif key == glfw.KEY_DOWN and obj:
            obj.transform.position = (*obj.transform.position[:2], obj.transform.position[2]+step)
        elif key == glfw.KEY_PAGE_UP and obj:
            obj.transform.position = (obj.transform.position[0], obj.transform.position[1]+step, obj.transform.position[2])
        elif key == glfw.KEY_PAGE_DOWN and obj:
            obj.transform.position = (obj.transform.position[0], obj.transform.position[1]-step, obj.transform.position[2])
        elif key == glfw.KEY_Q and obj:
            obj.transform.rotation = (obj.transform.rotation[0], obj.transform.rotation[1]-rotate_step, obj.transform.rotation[2])
        elif key == glfw.KEY_T and obj:
            obj.transform.rotation = (obj.transform.rotation[0], obj.transform.rotation[1]+rotate_step, obj.transform.rotation[2])
        elif key == glfw.KEY_1:
            self.scene.lighting["ambient"] = max(0.0, float(self.scene.lighting.get("ambient", .55))-.05)
        elif key == glfw.KEY_2:
            self.scene.lighting["ambient"] = min(2.0, float(self.scene.lighting.get("ambient", .55))+.05)
        elif key == glfw.KEY_3:
            self.scene.lighting["diffuse"] = max(0.0, float(self.scene.lighting.get("diffuse", .95))-.05)
        elif key == glfw.KEY_4:
            self.scene.lighting["diffuse"] = min(2.0, float(self.scene.lighting.get("diffuse", .95))+.05)
        elif key == glfw.KEY_5:
            self.scene.lighting["specular"] = max(0.0, float(self.scene.lighting.get("specular", .75))-.05)
        elif key == glfw.KEY_6:
            self.scene.lighting["specular"] = min(2.0, float(self.scene.lighting.get("specular", .75))+.05)
        elif key == glfw.KEY_A:
            light = list(self.scene.lighting.get("position", [3,4,5])); light[0] -= .25; self.scene.lighting["position"] = light
        elif key == glfw.KEY_D:
            light = list(self.scene.lighting.get("position", [3,4,5])); light[0] += .25; self.scene.lighting["position"] = light
        elif key == glfw.KEY_W:
            light = list(self.scene.lighting.get("position", [3,4,5])); light[1] += .25; self.scene.lighting["position"] = light
        elif key == glfw.KEY_X:
            light = list(self.scene.lighting.get("position", [3,4,5])); light[1] -= .25; self.scene.lighting["position"] = light
        elif key == glfw.KEY_Z:
            light = list(self.scene.lighting.get("position", [3,4,5])); light[2] -= .25; self.scene.lighting["position"] = light
        elif key == glfw.KEY_C:
            light = list(self.scene.lighting.get("position", [3,4,5])); light[2] += .25; self.scene.lighting["position"] = light
        elif key == glfw.KEY_H and action == glfw.PRESS:
            self._print_help()
        else:
            return
        if key not in (glfw.KEY_TAB, glfw.KEY_DELETE, glfw.KEY_V, glfw.KEY_S, glfw.KEY_E, glfw.KEY_F5, glfw.KEY_R, glfw.KEY_H):
            self._set_status(f"Edited scene | selected: {obj.name if obj else 'none'}")

    def _pick_object_screen(self, cursor):
        """Select the visible object's projected origin nearest the cursor."""
        candidates = []
        for index, obj in enumerate(self.scene.objects):
            if not obj.visible:
                continue
            center = project_world(obj.transform.position, self._frame_projection, self._frame_view,
                                   self._frame_view_width, self._frame_height)
            if center is None:
                continue
            distance = float(np.linalg.norm(np.asarray(cursor) - center))
            # A generous but bounded hit radius makes small primitives selectable.
            radius = max(18.0, min(42.0, 18.0 * max(obj.transform.scale)))
            if distance <= radius:
                candidates.append((distance, index))
        return min(candidates)[1] if candidates else None

    def _mouse_button(self, window, button, action, _mods):
        if action == glfw.PRESS and button == glfw.MOUSE_BUTTON_LEFT and self.overlay is not None:
            cursor_x, cursor_y = glfw.get_cursor_pos(window)
            window_width, window_height = glfw.get_window_size(window)
            panel_width = min(self.overlay.PANEL_WIDTH, window_width // 2)
            panel_y = cursor_y * self.overlay.HEIGHT / max(window_height, 1)
            if cursor_x < panel_width:
                panel_x = cursor_x * self.overlay.PANEL_WIDTH / max(panel_width, 1)
                self._handle_ui_action(self.overlay.action_at(panel_x, panel_y))
                return
            if cursor_x >= window_width - panel_width:
                panel_x = self.overlay.PANEL_WIDTH + (cursor_x - (window_width - panel_width)) * self.overlay.PANEL_WIDTH / max(panel_width, 1)
                self._handle_ui_action(self.overlay.action_at(panel_x, panel_y))
                return
        if action == glfw.PRESS and button == glfw.MOUSE_BUTTON_LEFT:
            obj = self._selected()
            if self._frame_projection is not None and self._frame_view is not None:
                win_w, win_h = glfw.get_window_size(window)
                fb_w, fb_h = glfw.get_framebuffer_size(window)
                sx, sy = fb_w / max(win_w, 1), fb_h / max(win_h, 1)
                cx, cy = glfw.get_cursor_pos(window)
                panel_width = min(EditorOverlay.PANEL_WIDTH, fb_w // 2)
                cursor = (cx*sx - panel_width, cy*sy)
                hit_index = self._pick_object_screen(cursor)
                # Preserve gizmo dragging when the cursor is on one of its handles.
                on_gizmo = False
                if obj and self.gizmo_enabled:
                    glen = max(0.65, min(1.8, self.distance * 0.16))
                    on_gizmo = (pick_rotation_ring(cursor, obj.transform.position, self._frame_projection,
                        self._frame_view, self._frame_view_width, self._frame_height, radius=glen) is not None
                        if self.gizmo_mode == "rotate" else
                        pick_axis(cursor, obj.transform.position, self._frame_projection, self._frame_view,
                        self._frame_view_width, self._frame_height, axis_length=glen) is not None)
                if hit_index is not None and not on_gizmo:
                    self.selected_index = hit_index
                    obj = self._selected()
                    self._set_status(f"Selected {obj.name} (instance {obj.instance_id})")
            if obj and self.gizmo_enabled and self._frame_projection is not None:
                win_w, win_h = glfw.get_window_size(window)
                fb_w, fb_h = glfw.get_framebuffer_size(window)
                sx, sy = fb_w / max(win_w, 1), fb_h / max(win_h, 1)
                cx, cy = glfw.get_cursor_pos(window)
                cursor = (cx*sx, cy*sy)
                gizmo_length = max(0.65, min(1.8, self.distance * 0.16))
                if self.gizmo_mode == "rotate":
                    axis_index = pick_rotation_ring(cursor, obj.transform.position, self._frame_projection,
                                                     self._frame_view, self._frame_view_width, self._frame_height,
                                                     radius=gizmo_length)
                    center = project_world(obj.transform.position, self._frame_projection, self._frame_view,
                                           self._frame_view_width, self._frame_height)
                    if axis_index is not None and center is not None:
                        self._push_undo()
                        self.gizmo_drag = {"mode":"rotate", "axis":axis_index, "center":center,
                                           "last_angle":screen_angle(cursor, center),
                                           "rotation":tuple(obj.transform.rotation)}
                        self.drag_button = button
                        return
                else:
                    picked = pick_axis(cursor, obj.transform.position, self._frame_projection,
                                       self._frame_view, self._frame_view_width, self._frame_height,
                                       axis_length=gizmo_length)
                    if picked:
                        axis_index, projected_axis = picked
                        self._push_undo()
                        self.gizmo_drag = {"mode":self.gizmo_mode, "axis":axis_index, "vector":projected_axis,
                                           "cursor":np.asarray(cursor, dtype=float),
                                           "position":tuple(obj.transform.position),
                                           "scale":tuple(obj.transform.scale), "axis_length":gizmo_length}
                        self.drag_button = button
                        return
        if action == glfw.PRESS and button in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            self.drag_button = button
            self.last_cursor = glfw.get_cursor_pos(window)
        elif action == glfw.RELEASE:
            self.drag_button = None
            self.last_cursor = None
            self.gizmo_drag = None

    def _cursor_pos(self, window, xpos, ypos):
        if self.drag_button is None:
            return
        if self.gizmo_drag is not None:
            obj = self._selected()
            if obj is None:
                return
            win_w, win_h = glfw.get_window_size(window)
            fb_w, fb_h = glfw.get_framebuffer_size(window)
            panel_width = min(EditorOverlay.PANEL_WIDTH, fb_w // 2)
            current = np.array([xpos*fb_w/max(win_w,1) - panel_width, ypos*fb_h/max(win_h,1)])
            axis = self.gizmo_drag["axis"]
            if self.gizmo_drag["mode"] == "rotate":
                angle = screen_angle(current, self.gizmo_drag["center"])
                delta = (angle-self.gizmo_drag["last_angle"]+np.pi)%(2*np.pi)-np.pi
                rotation = list(obj.transform.rotation)
                rotation[axis] += float(np.degrees(delta))
                obj.transform.rotation = tuple(rotation)
                self.gizmo_drag["last_angle"] = angle
            else:
                amount = drag_axis_delta(current-self.gizmo_drag["cursor"], self.gizmo_drag["vector"],
                                         self.gizmo_drag["axis_length"])
                if self.gizmo_drag["mode"] == "translate":
                    position = list(self.gizmo_drag["position"])
                    position[axis] += amount
                    obj.transform.position = tuple(position)
                else:
                    scale = list(self.gizmo_drag["scale"])
                    scale[axis] = max(0.05, scale[axis] + amount)
                    obj.transform.scale = tuple(scale)
                self.gizmo_drag["cursor"] = current
                self.gizmo_drag["position"] = tuple(obj.transform.position)
                self.gizmo_drag["scale"] = tuple(obj.transform.scale)
            self._refresh_overlay()
            return
        if self.last_cursor is None:
            return
        old_x, old_y = self.last_cursor
        dx, dy = xpos-old_x, ypos-old_y
        self.last_cursor = (xpos, ypos)
        if self.ui_mode == "generate" and self.preview_scene is not None:
            if self.drag_button == glfw.MOUSE_BUTTON_LEFT:
                self.preview_yaw += dx * 0.35
                self.preview_pitch = max(-85.0, min(85.0, self.preview_pitch - dy * 0.35))
            else:
                scale = self.preview_distance * 0.002
                yaw = math.radians(self.preview_yaw)
                self.preview_target[0] -= dx * scale * math.cos(yaw)
                self.preview_target[2] += dx * scale * math.sin(yaw)
                self.preview_target[1] += dy * scale
        elif self.drag_button == glfw.MOUSE_BUTTON_LEFT:
            self.yaw += dx * 0.35
            self.pitch = max(-85.0, min(85.0, self.pitch - dy * 0.35))
        else:
            scale = self.distance * 0.002
            yaw = math.radians(self.yaw)
            self.target[0] -= dx * scale * math.cos(yaw)
            self.target[2] += dx * scale * math.sin(yaw)
            self.target[1] += dy * scale

    def _scroll(self, _window, _xoffset, yoffset):
        if self.ui_mode == "generate" and self.preview_scene is not None:
            self.preview_distance = max(1.0, min(40.0, self.preview_distance * (0.9 ** yoffset)))
        else:
            self.distance = max(1.0, min(40.0, self.distance * (0.9 ** yoffset)))

    def _print_help(self):
        print("""
=== Scene Editor Controls ===
Mouse: left-drag orbit | right-drag pan | scroll zoom
TAB: select next object | click object: select | DELETE: delete | V: visibility
F2: rename | SHIFT+D: duplicate | F: focus camera | BACKSPACE: reset TRS
Arrows: move selected object in X/Z | PageUp/PageDown: move Y
Q/T: rotate selected object around Y | [ / ]: scale down/up
1/2: ambient light down/up | 3/4: diffuse light down/up
A/D: move light X | W/X: move light Y | Z/C: move light Z
G: toggle gizmo | 7: translate, 8/R: rotate, 9: scale
Drag colored handles/rings to manipulate the selected object
HOME: reset camera
CTRL+Z: undo | CTRL+Y: redo
Use the right panel for material color/pattern, camera FOV and background presets.
CTRL+S: save scene | E: export one labeled sample | F5: save + export
Drag OBJ/PLY files into the editor window to import them
ESC: quit
=============================
""")

    def save(self):
        path = Path(self.current_scene_path) if self.current_scene_path else ROOT / "config" / "editor_scene.yaml"
        save_scene(self.scene, path)
        self._set_status(f"Saved {path.name}")
        print(f"[saved] {path}")

    def export(self):
        if not self.scene.objects:
            self._set_status("Nothing to export: scene has no objects")
            return
        try:
            self.save()
            width, height = EXPORT_SIZE
            projection, view = self._camera_matrices(width, height)
            if self.capture is None:
                self.capture = SceneCapture(width, height)
            # CaptureFramebuffer does not change the viewport automatically.
            # Match the viewport to the off-screen target, then restore the editor viewport.
            GL.glViewport(0, 0, width, height)
            rgb, ids, depth = self.capture.capture(self.scene, self.gpu_cache, self.renderer, projection, view, self.current_scene_path)
            window_width, window_height = glfw.get_framebuffer_size(self.window)
            GL.glViewport(0, 0, window_width, window_height)
            output = ROOT / "data" / "editor_export"
            export_sample(output, "editor_scene", self.scene, rgb, ids, depth, NEAR, FAR, image_id=1)
            self._set_status(f"Exported RGB, depth, masks, boxes and labels to data/editor_export")
            print(f"[exported] {output}")
        except Exception as exc:
            self._set_status(f"Export failed: {exc}")
            print(f"[export error] {exc}")

    def run(self):
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        self.window = glfw.create_window(self.width, self.height, "Synthetic Image Generator - Scene Editor", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not create OpenGL 3.3 editor window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        try:
            # A valid OpenGL context is now current: it is safe to create VAOs/VBOs
            # and compile shaders. Loading CPU mesh data alone does not require a context.
            print(f"OpenGL: {GL.glGetString(GL.GL_VERSION).decode()}")
            self._load_scene_assets()
            self.renderer = Renderer()
            self.background_renderer = BackgroundRenderer()
            self.overlay = EditorOverlay()
            self.gizmo = TranslateGizmo()
            glfw.set_key_callback(self.window, self._key_callback)
            glfw.set_char_callback(self.window, self._char_callback)
            glfw.set_mouse_button_callback(self.window, self._mouse_button)
            glfw.set_cursor_pos_callback(self.window, self._cursor_pos)
            glfw.set_scroll_callback(self.window, self._scroll)
            glfw.set_drop_callback(self.window, self._import_dropped)
            self._print_help()
            self._set_status(f"{self.scene.name} | {len(self.scene.objects)} objects")
            while not glfw.window_should_close(self.window):
                glfw.poll_events()
                width, height = glfw.get_framebuffer_size(self.window)
                if width <= 0 or height <= 0:
                    continue
                panel_width = min(EditorOverlay.PANEL_WIDTH, width // 2)
                view_width = max(1, width - 2 * panel_width)
                GL.glViewport(panel_width, 0, view_width, height)
                render_scene = self.scene
                if self.ui_mode == "generate":
                    try:
                        self._build_generation_preview()
                    except Exception as exc:
                        self.preview_scene = None
                        self.status = f"Preview failed: {exc}"
                    render_scene = self.preview_scene
                    if self.preview_scene is not None:
                        p = math.radians(self.preview_pitch); y = math.radians(self.preview_yaw)
                        camera_pos = self._preview_camera_position()
                        projection = perspective(float(render_scene.camera.get("fov", 45.0)), view_width / max(height, 1), NEAR, FAR)
                        view = look_at(camera_pos, self.preview_target)
                    else:
                        projection, view = self._camera_matrices(view_width, height)
                else:
                    projection, view = self._camera_matrices(view_width, height)
                GL.glClearColor(*(render_scene.background_color if render_scene is not None else (0.035, 0.045, 0.065, 1.0)))
                GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
                if render_scene is not None:
                    try:
                        bg_scene_path = self.gen_config.get("scene_path") if self.ui_mode == "generate" else self.current_scene_path
                        self.background_renderer.set_environment(render_scene.environment, bg_scene_path)
                        self.background_renderer.draw(view_width, height, render_scene.environment)
                    except Exception as exc:
                        self.status = f"Background unavailable: {exc}"
                    for obj in render_scene.visible_objects():
                        key = obj.metadata.get("_resolved_model_path")
                        if not key:
                            path = self._resolve_path(obj.model_path)
                            key = self._ensure_gpu_mesh(path, obj.metadata.get("texture_override_path"))
                            obj.metadata["_resolved_model_path"] = key
                        self.renderer.render(
                            self.gpu_cache[key], projection, view @ object_model_matrix(obj.transform, obj.metadata),
                            material=obj.metadata.get("material", {}), lighting=render_scene.lighting,
                            preview_mode=self.render_preview_mode,
                        )
                self._frame_projection, self._frame_view = projection, view
                self._frame_view_width, self._frame_height = view_width, height
                selected = self._selected() if self.ui_mode == "scene" else None
                if selected and selected.visible and self.gizmo_enabled and self.gizmo:
                    gizmo_length = max(0.65, min(1.8, self.distance * 0.16))
                    self.gizmo.draw(selected.transform.position, projection, view, gizmo_length, self.gizmo_mode)
                GL.glViewport(0, 0, width, height)
                self.overlay.draw(width, height)
                glfw.swap_buffers(self.window)
        finally:
            if self.capture:
                self.capture.release()
            if self.overlay:
                self.overlay.release()
            if self.gizmo:
                self.gizmo.release()
            for mesh in self.gpu_cache.values():
                mesh.release()
            if self.background_renderer:
                self.background_renderer.release()
            if self.renderer:
                self.renderer.release()
            glfw.destroy_window(self.window)
            glfw.terminate()
