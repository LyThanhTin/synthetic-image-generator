# Milestone 6 — Final Integration, Editor, and Validation

> This document records the final integration state represented by the current repository. Earlier editor/UI prototypes described in previous development notes have been superseded by the OpenGL Scene Editor.

## Included

- Interactive OpenGL Scene Editor launched with `--editor`.
- Scene Mode for hierarchy management, OBJ/PLY import, object transforms, material editing, camera/lighting/background configuration, scene save/load, and sample export.
- Generate Mode for dataset generation from a saved scene or imported model collection.
- Command-line dataset generation for saved-scene and random-scene workflows.
- Per-sample quality checks and dataset-level COCO/YOLO metadata.
- Environment Background with solid color, built-in image presets, custom image import, and Cover/Stretch fitting.
- Diffuse texture import, OBJ/MTL diffuse-map loading, PLY vertex colors/UV support, and automatic planar UV fallback.

## Launch the editor

```powershell
python -m src.main --editor
```

Open a particular scene:

```powershell
python -m src.main --editor --scene config/demo_scene.yaml
```

## Generate via CLI

```powershell
python -m src.main --generate --scene config/demo_scene.yaml --samples 20 --vary --seed 42 --output data/generated --width 640 --height 480
```

Random-scene mode:

```powershell
python -m src.main --generate --random --count 8 --samples 20 --seed 42 --output data/generated --width 640 --height 480
```

## Validation

Each exported sample includes a quality report checking RGB shape, instance/depth alignment, finite nonnegative depth, annotation bounds, and correspondence between annotations and visible instance IDs.

For a final local acceptance check:
1. Launch the editor on the target machine.
2. Open and save `config/demo_scene.yaml`.
3. Import at least one OBJ and one PLY model.
4. Test a textured model and an environment background image.
5. Generate at least 3 samples at the target resolution.
6. Inspect RGB, instance-ID maps, masks, depth, COCO JSON, YOLO labels, and quality reports.

## Verification boundary

Python compilation and CPU-side tests do not certify the target machine's OpenGL driver, shader compilation, framebuffer completeness, or visual quality. The full graphics pipeline must be exercised on a machine with a working OpenGL 3.3 Core context.

## Known limitations

- Depth is camera-space distance in model-coordinate units; it is not calibrated to meters unless model units are meters.
- YOLO export is object-detection format (bounding boxes). Instance masks and COCO polygon segmentation provide segmentation-oriented outputs.
- Environment images are visual backgrounds only; they do not illuminate objects.
- Automatic UV mapping is a planar per-polygon fallback, not general UV unwrapping.
- The renderer does not implement full PBR, normal mapping, HDRI/IBL, or advanced transparency.
- Occlusion statistics use bounding-box overlap as a coarse proxy, not a pixel-accurate occlusion ratio.
- Train/validation splitting is deterministic and image-level, not category-stratified.
