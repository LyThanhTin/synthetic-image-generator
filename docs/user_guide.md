# User Guide

## 1. Install

Use Python 3.12 and a desktop environment with an OpenGL 3.3 Core-capable graphics driver.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked by PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run commands from the repository root.

## 2. Launch the Scene Editor

```bash
python -m src.main --editor
```

To open a particular scene:

```bash
python -m src.main --editor --scene config/demo_scene.yaml
```

The editor has two main modes:

- **Scene Mode:** manage the scene hierarchy, import OBJ/PLY models, edit object transforms and materials, configure the camera and lighting, configure the background, and save the scene.
- **Generate Mode:** configure dataset generation from a saved scene or a set of imported model files, then choose sample count, resolution, seed, variation, and output directory.

The editor uses the existing renderer and dataset capture/export pipeline.

## 3. Scene editing

### Models

Import `.obj` or `.ply` models into the scene. Keep external dependencies available:
- OBJ models may refer to MTL files and texture images using relative paths.
- PLY models may contain vertex RGB colors and per-vertex UV properties.
- Models without usable UV coordinates receive automatic planar per-polygon UVs when supported by the loader.

### Materials and textures

OBJ diffuse maps declared by `map_Kd` are loaded automatically when their paths resolve. In Scene Mode, select an object and use **IMPORT TEXTURE...** to assign a manual diffuse texture override.

The manual override is stored in the object's scene metadata as `texture_override_path`. Keep the referenced image at the same path when reopening the scene.

### Environment background

The environment panel supports:
- **Solid:** use the scene's `background_color`.
- **Image:** use one of the built-in presets or import a custom image.
- **Fit:** choose `Cover` or `Stretch`.

Built-in presets are Blue Sky, Cloudy Sky, Sunset, Mountain, Space, and Studio. Custom images can be PNG, JPG/JPEG, BMP, or TGA, subject to Pillow decoder support.

The environment image is a visual background only. It does not illuminate the objects and is excluded from instance IDs, masks, bounding boxes, and object annotations. See [environment-background.md](environment-background.md).

## 4. Generate a dataset from the command line

### Saved scene

```powershell
python -m src.main --generate --scene config/demo_scene.yaml --samples 20 --vary --seed 42 --output data/generated --width 640 --height 480
```

### Random scenes from the included sample models

```powershell
python -m src.main --generate --random --samples 20 --count 8 --seed 42 --output data/generated --width 640 --height 480
```

Important options:

| Option | Meaning |
|---|---|
| `--scene` | YAML scene file |
| `--generate` | Run off-screen dataset generation |
| `--random` | Generate random scenes instead of loading the specified scene |
| `--samples` | Number of samples to generate |
| `--count` | Number of objects in random-scene mode |
| `--seed` | Random seed |
| `--vary` | Apply reproducible camera/background/lighting variation |
| `--output` | Output directory |
| `--width`, `--height` | Output image dimensions |
| `--editor` | Launch the interactive editor |

Run `python -m src.main --help` for the full argument list.

## 5. Preview a scene or model

Launch the default scene preview:

```bash
python -m src.main
```

Preview one model:

```bash
python -m src.main --model assets/models/cube.obj
```

The preview requires a working OpenGL 3.3 Core context.

## 6. Dataset outputs

For each sample, the generator writes:

- `sample_XXXXXX.png` — RGB image.
- `sample_XXXXXX_instance_ids.png` — 16-bit categorical instance-ID map; background ID is 0.
- `sample_XXXXXX_mask_XXXX.png` — binary mask for each visible instance.
- `sample_XXXXXX_depth.npy` — float32 camera-space depth; background is 0.
- `sample_XXXXXX_depth.png` — normalized 16-bit depth visualization.
- `sample_XXXXXX.txt` — YOLO labels.
- `sample_XXXXXX_coco.json` — COCO annotation file for the sample.
- `sample_XXXXXX_metadata.json` — scene and camera metadata.
- `sample_XXXXXX_quality.json` — per-sample validation results and statistics.

Dataset-level files:
- `annotations_coco.json`
- `classes.txt`
- `split.json`
- `dataset_summary.json`
- `visualizations/` — inspection images for instance IDs, masks, bounding boxes, and depth.

The `.npy` depth array is the numeric depth output. The `.png` depth file is only a visualization and should not be used as the numeric source of truth. Depth units follow the model coordinate system.

## 7. Validation

If the test suite is included in your checkout, install development dependencies and run:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

For a generated dataset, inspect:
- RGB, instance-ID, and depth dimensions match.
- Background pixels have instance ID 0 and depth 0.
- Each visible object has a corresponding mask and annotation.
- Bounding boxes enclose the corresponding visible mask.
- COCO and YOLO category mappings are consistent.
- `dataset_summary.json` reports the expected number of samples.

## 8. Troubleshooting

- **GLFW initialization failed:** update the graphics driver and run in a desktop session.
- **Could not create OpenGL 3.3 Core window:** verify that the GPU and driver support OpenGL 3.3 Core.
- **Shader compilation failed:** retain the complete terminal error; it includes the shader log.
- **Model or texture not found:** check the path in the scene YAML. Relative paths should resolve from the scene/repository context used by the application.
- **PLY texture cannot be applied:** confirm that the PLY contains supported per-vertex UV properties (`u/v`, `s/t`, or `texture_u/texture_v`). Meshes without UVs use automatic planar mapping in the current loader; if the file uses an unsupported face-level UV convention, convert it or provide supported per-vertex UV data.
- **Custom background is missing after reopening:** keep the image at the path stored in the scene YAML, or re-import it.
- **Editor does not launch:** verify the virtual environment is active and all dependencies are installed.


## Import Model Normalization

In **Scene Mode**, the **IMPORT NORMALIZATION** toggle is below the Import/Duplicate/Rename controls.

- **AUTO** is enabled by default. Newly imported OBJ/PLY models are uniformly scaled so their longest bounding-box dimension becomes 2.0 scene units, and their bounding-box center is moved to the origin.
- Switch to **ORIGINAL** before importing when you want to preserve the source model's original size and coordinates.
- The setting applies to future imports; it does not retroactively change objects already in the scene.
- Normalization does not modify the source OBJ/PLY file. Its scale and center are stored in each object's scene metadata, so the appearance is retained when the scene is saved and reopened.
- The object Scale controls remain available and are applied after import normalization.

The same normalized model matrix is used for viewport rendering and dataset capture, keeping RGB, instance-ID masks, and depth geometry aligned. The target size is 2.0 scene units; these units are inherited from the source model and should not automatically be interpreted as meters.
