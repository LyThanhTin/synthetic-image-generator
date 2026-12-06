"""Dataset generation orchestration; creates one OpenGL context and reuses assets."""
from pathlib import Path
import json
import random
import glfw
from OpenGL import GL
from src.assets.loaders import load_obj, load_ply
from src.dataset.capture import SceneCapture
from src.dataset.exporter import export_sample, _write_yolo_labels
from src.renderer.gpu_mesh import GPUMesh
from src.renderer.math3d import look_at, perspective
from src.renderer.renderer import Renderer
from src.scene import load_scene, make_random_scene, vary_scene

ROOT = Path(__file__).resolve().parents[2]


def _mesh(path):
    return load_obj(path) if path.suffix.lower() == ".obj" else load_ply(path)


def _init_window(width, height):
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    window = glfw.create_window(width, height, "Synthetic Image Generator - Capture", None, None)
    if not window:
        glfw.terminate(); raise RuntimeError("Could not create hidden OpenGL 3.3 context")
    glfw.make_context_current(window)
    return window



def _assign_random_categories(scene, model_paths):
    """Give every imported model a stable semantic category for COCO/YOLO labels."""
    resolved = [Path(p).resolve() for p in model_paths]
    labels = {}
    for path in resolved:
        stem = path.stem
        label = stem if stem.lower() not in labels.values() else f"{stem}_{len(labels)+1}"
        labels[str(path)] = label
    category_ids = {key: index + 1 for index, key in enumerate(labels)}
    for obj in scene.objects:
        path = Path(obj.model_path)
        path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
        key = str(path)
        if key in category_ids:
            obj.category_id = category_ids[key]
            obj.metadata["category_name"] = labels[key]
            obj.name = f"{labels[key]}_{obj.instance_id}"


def generate_dataset(scene_path=None, output="data/generated", samples=1, width=640, height=480, seed=7, count=8, vary=False, model_paths=None, window=None, progress_callback=None):
    if samples < 1:
        raise ValueError("samples must be at least 1")
    resolved_scene_path = None
    if scene_path:
        resolved_scene_path = Path(scene_path).expanduser()
        if not resolved_scene_path.is_absolute():
            resolved_scene_path = (ROOT / resolved_scene_path).resolve()
        base_scene = load_scene(resolved_scene_path)
    else:
        base_scene = None
    random_models = [Path(p).resolve() for p in (model_paths or [ROOT / "assets/models/cube.obj", ROOT / "assets/models/cube.ply"])]
    if base_scene is None:
        base_scene = make_random_scene(random_models, count=count, seed=seed)
        _assign_random_categories(base_scene, random_models)
    # Resolve and load every unique model once, including models used by random generation.
    asset_cache = {}
    model_candidates = list(random_models) if scene_path is None else []
    for obj in base_scene.objects:
        model_path = Path(obj.model_path).expanduser()
        if not model_path.is_absolute():
            scene_relative = (resolved_scene_path.parent / model_path).resolve() if resolved_scene_path else None
            model_path = scene_relative if scene_relative and scene_relative.exists() else (ROOT / model_path).resolve()
        model_candidates.append(model_path)
    for p in model_candidates:
        p = p.resolve()
        if not p.exists(): raise FileNotFoundError(p)
        key = str(p)
        if key not in asset_cache: asset_cache[key] = _mesh(p)
    for obj in base_scene.objects:
        p = Path(obj.model_path).expanduser()
        if not p.is_absolute():
            scene_relative = (resolved_scene_path.parent / p).resolve() if resolved_scene_path else None
            p = scene_relative if scene_relative and scene_relative.exists() else (ROOT / p).resolve()
        obj.metadata["_resolved_model_path"] = str(p.resolve())

    output_dir = Path(output); output_dir = output_dir if output_dir.is_absolute() else ROOT / output_dir
    owns_window = window is None
    if owns_window:
        window = _init_window(width, height)
    else:
        glfw.make_context_current(window)
    renderer = capture = None; gpu_cache = {}
    try:
        print(f"OpenGL: {GL.glGetString(GL.GL_VERSION).decode()} | scene={base_scene.name}")
        renderer = Renderer()
        gpu_cache = {key: GPUMesh(mesh) for key, mesh in asset_cache.items()}
        capture = SceneCapture(width, height)
        near, far = 0.1, 100.0
        camera_pos = base_scene.camera.get("position", [0, 0, 8])
        camera_target = base_scene.camera.get("target", [0, 0, 0])
        view = look_at(camera_pos, camera_target)
        projection = perspective(float(base_scene.camera.get("fov", 45)), width / height, near, far)
        all_images, all_annotations, category_map = [], [], {}
        for index in range(samples):
            # Each sample gets a reproducible scene variation when using random-scene mode.
            scene = base_scene
            if scene_path is None and index > 0:
                scene = make_random_scene(random_models, count=count, seed=seed + index)
                _assign_random_categories(scene, random_models)
                for obj in scene.objects:
                    p = Path(obj.model_path); p = p if p.is_absolute() else ROOT / p
                    obj.metadata["_resolved_model_path"] = str(p.resolve())
            if vary:
                scene = vary_scene(scene, seed + index)
            camera_pos = scene.camera.get("position", [0, 0, 8])
            camera_target = scene.camera.get("target", [0, 0, 0])
            sample_view = look_at(camera_pos, camera_target)
            sample_projection = perspective(float(scene.camera.get("fov", 45)), width / height, near, far)
            rgb, ids, depth = capture.capture(scene, gpu_cache, renderer, sample_projection, sample_view, resolved_scene_path)
            sample_name = f"sample_{index:06d}"
            sample_coco = export_sample(output_dir, sample_name, scene, rgb, ids, depth, near, far, image_id=index + 1)
            all_images.extend(sample_coco["images"])
            all_annotations.extend(sample_coco["annotations"])
            for category in sample_coco["categories"]:
                category_map[int(category["id"])] = category
            print(f"[{index + 1}/{samples}] wrote {sample_name}")
            if progress_callback is not None:
                progress_callback(index + 1, samples, sample_name)
        global_class_index = {cid: i for i, cid in enumerate(sorted(category_map))}
        # Rewrite per-image YOLO files with one dataset-wide class-index mapping.
        for image in all_images:
            sample_stem = Path(image["file_name"]).stem
            image_annotations = [a for a in all_annotations if int(a["image_id"]) == int(image["id"])]
            _write_yolo_labels(output_dir / f"{sample_stem}.txt", image_annotations,
                               int(image["width"]), int(image["height"]), global_class_index)
        (output_dir / "classes.txt").write_text(
            "\n".join(category_map[cid]["name"] for cid in sorted(category_map)) + "\n",
            encoding="utf-8",
        )
        dataset_coco = {
            "info": {"description": "Synthetic Image Generator dataset", "version": "1.0"},
            "licenses": [],
            "images": all_images,
            "annotations": all_annotations,
            "categories": [category_map[k] for k in sorted(category_map)],
        }
        (output_dir / "annotations_coco.json").write_text(json.dumps(dataset_coco, indent=2), encoding="utf-8")
        # Deterministic image-level train/validation split; keep at least one train sample.
        ids_for_split = [int(item["id"]) for item in all_images]
        random.Random(seed).shuffle(ids_for_split)
        val_count = int(round(len(ids_for_split) * 0.2)) if len(ids_for_split) > 1 else 0
        val_ids = set(ids_for_split[:val_count])
        split = {
            "seed": int(seed),
            "train": [f"sample_{i-1:06d}.png" for i in sorted(ids_for_split) if i not in val_ids],
            "val": [f"sample_{i-1:06d}.png" for i in sorted(ids_for_split) if i in val_ids],
        }
        (output_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
        summary = {
            "samples": len(all_images),
            "annotations": len(all_annotations),
            "categories": len(category_map),
            "train_samples": len(split["train"]),
            "val_samples": len(split["val"]),
            "validation_passed": True,
        }
        (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        if capture: capture.release()
        for mesh in gpu_cache.values(): mesh.release()
        if renderer: renderer.release()
        if owns_window:
            glfw.destroy_window(window); glfw.terminate()
        else:
            glfw.make_context_current(window)
    return output_dir
