# Synthetic Image Generator

A Python application built with Modern OpenGL 3.3 for creating synthetic image datasets and ground-truth annotations from configurable 3D scenes.

The generator produces aligned RGB images, instance-ID maps, per-instance masks, bounding boxes, depth maps, and COCO/YOLO annotations. It includes an interactive scene editor, OBJ/PLY asset import, diffuse texture support, automatic UV generation for meshes without UVs, and image-based visual environment backgrounds.

## Features

- **Interactive Scene Editor** — create and edit scenes, import OBJ/PLY models, transform and duplicate objects, edit materials, camera, lighting, and environment backgrounds.
- **3D rendering** — OpenGL 3.3 Core renderer with Phong shading and textured rendering.
- **Asset import** — OBJ/MTL and PLY support, including vertex colors and supported UV coordinate formats.
- **Texture workflow** — automatic OBJ `map_Kd` loading, manual texture override, and automatic per-polygon UV generation when usable UVs are absent.
- **Environment Background** — solid-color or image background, built-in presets, custom PNG/JPG/BMP/TGA image, and Cover/Stretch fitting.
- **Dataset generation** — fixed-scene or random-scene generation, optional seeded scene variation, and configurable image resolution.
- **Ground truth** — RGB, 16-bit instance-ID PNG, per-instance binary masks, bounding boxes, depth maps, COCO JSON, and YOLO labels.
- **Reproducibility and validation** — seeded generation, per-sample quality report, dataset summary, and deterministic train/validation split.

## Requirements

- Python **3.12** recommended.
- A desktop environment with an OpenGL **3.3 Core** capable graphics driver.
- Windows, Linux, or macOS with a working GLFW/OpenGL installation.
- Runtime Python dependencies are listed in `requirements.txt`.

## Installation

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation:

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

Run commands from the repository root. A graphical desktop session is required for the editor, preview renderer, and OpenGL dataset capture.

## Run the application

### Interactive Scene Editor

```bash
python -m src.main --editor
```

Open a particular scene:

```bash
python -m src.main --editor --scene config/demo_scene.yaml
```

The editor provides Scene Mode and Generate Mode. Scene Mode is used to edit and save a YAML scene. Generate Mode is used to configure and run dataset generation from a saved scene or imported model files.

### Scene preview

```bash
python -m src.main
```

Preview a specific model:

```bash
python -m src.main --model assets/models/cube.obj
python -m src.main --model assets/models/cube.ply
```

### Generate a dataset from a saved scene

```bash
python -m src.main --generate `
  --scene config/demo_scene.yaml `
  --samples 20 `
  --vary `
  --seed 42 `
  --output data/generated `
  --width 640 `
  --height 480
```

The same command on Linux/macOS can be written on one line or with shell line continuations.

### Generate random scenes

```bash
python -m src.main --generate --random --samples 20 --count 8 --seed 42 --output data/generated --width 640 --height 480
```

Use `--help` to see all command-line options:

```bash
python -m src.main --help
```

## Dataset outputs

For each generated sample (for example, `sample_000000`), the output directory contains:

| File | Description |
|---|---|
| `sample_XXXXXX.png` | RGB image |
| `sample_XXXXXX_instance_ids.png` | 16-bit categorical instance-ID map; background ID is 0 |
| `sample_XXXXXX_mask_XXXX.png` | Binary mask for an individual visible instance |
| `sample_XXXXXX_depth.npy` | Float32 camera-space depth values; background is 0 |
| `sample_XXXXXX_depth.png` | Normalized 16-bit depth visualization, not the metric depth source |
| `sample_XXXXXX.txt` | YOLO labels (`class_id cx cy width height`, normalized) |
| `sample_XXXXXX_coco.json` | COCO annotations for one sample |
| `sample_XXXXXX_metadata.json` | Scene, object, camera, and output metadata |
| `sample_XXXXXX_quality.json` | Per-sample validation and visibility statistics |

The dataset-level files are:

- `annotations_coco.json` — combined COCO images, annotations, and categories.
- `classes.txt` — global class order used by YOLO labels.
- `split.json` — deterministic train/validation image split.
- `dataset_summary.json` — sample, annotation, category, and split counts.
- `visualizations/` — colorized instance IDs, mask overlays, bounding-box previews, and depth previews for inspection.

Depth values in `.npy` are positive camera-space distances in the same coordinate units as the input models. They are not necessarily physical meters unless the model scale is defined in meters. The `.png` depth image is a visualization and should not be used as the numeric depth ground truth.

## Scene configuration

Scenes are stored as YAML. The included example is `config/demo_scene.yaml`.

A scene can define:
- Scene name, random seed, background color, and environment background.
- Camera position, target, and field of view.
- Phong lighting parameters.
- Object instances, model paths, category IDs, visibility, transforms, and per-object metadata such as material settings and texture overrides.

Environment background example:

```yaml
scene:
  background_color: [0.055, 0.075, 0.11, 1.0]
  environment:
    mode: image
    preset: blue_sky
    image_path: null
    fit: cover
```

Set `mode: solid` to use `background_color`. Set `mode: image` to use a built-in preset or a custom image path. See [Environment Background](docs/environment-background.md).

## Asset and texture support

- **OBJ:** vertex positions, texture coordinates, triangulated polygon faces, and MTL diffuse texture references (`map_Kd`) are supported by the current importer.
- **PLY:** ASCII and binary PLY parsing, vertex colors, and per-vertex UV pairs named `u/v`, `s/t`, or `texture_u/texture_v` are supported.
- **Automatic UV mapping:** when usable UV coordinates are absent, planar UVs are generated independently per polygon. This is a practical fallback for simple planar geometry, not a general-purpose UV unwrapping algorithm.
- **Manual texture override:** the editor can assign a diffuse image to a selected model instance. The override path is stored in scene metadata; keep the image file available when reopening the scene.
- **Environment images:** built-in backgrounds are stored under `assets/backgrounds/`; custom image paths are stored in the scene YAML.

Current rendering is not a complete PBR pipeline. Normal maps, metallic/roughness workflows, HDRI image-based lighting, and full transparency/material compositing are outside the current scope.

## Repository structure

```text
synthetic-image-generator/
├── assets/
│   ├── backgrounds/       # Built-in environment background images
│   ├── fonts/             # Editor fonts
│   ├── models/             # Sample OBJ/PLY models
│   └── textures/           # Sample texture images
├── cglibs/                 # Reused course graphics helper code
├── config/                 # Default and demo scene YAML files
├── data/
│   └── samples/            # Tracked sample-data placeholder
├── docs/                   # User, feature, and milestone documentation
├── src/
│   ├── assets/             # Mesh data and OBJ/PLY loaders
│   ├── dataset/            # OpenGL capture, depth, masks, and export
│   ├── editor/             # Interactive scene editor
│   ├── renderer/           # OpenGL renderer, background renderer, shaders
│   ├── scene/              # Scene model, YAML I/O, and variation
│   ├── ui/                 # Editor UI components
│   └── main.py             # Application entry point
├── .gitignore
├── README.md
├── requirements.txt
└── requirements-dev.txt
```

## Documentation

- [User Guide](docs/user_guide.md) — installation, editor workflow, generation, outputs, and troubleshooting.
- [Setup](docs/setup.md) — short setup reference.
- [Environment Background](docs/environment-background.md) — presets, custom images, fit modes, and ground-truth behavior.
- [Automatic UV Mapping](docs/automatic-uv-mapping.md) — OBJ/PLY UV fallback behavior and limitations.
- [Texture Rendering](docs/final-texture-rendering.md) — MTL loading, manual texture overrides, and rendering behavior.
- [PLY Texture Support](docs/ply-texture-support.md) — supported PLY UV properties.
- [Milestones 1–6](docs/milestone1.md) — implementation history and milestone-level functionality.
- [Assignment 1 Code Reuse](docs/assignment1_reuse.md) — reused components and architectural notes.

## Development and validation

Install optional development tools:

```bash
pip install -r requirements-dev.txt
```

Run the automated tests if the test suite is present in your working checkout:

```bash
python -m pytest -q
```

Check command-line options without opening a window:

```bash
python -m src.main --help
```

OpenGL runtime behavior must be verified on a machine with a working OpenGL 3.3 Core context. CPU-side tests and Python compilation do not replace an interactive runtime check.

## Known limitations

- Environment images are visual backgrounds only. They do not illuminate objects and are not HDRI/IBL.
- Automatic UV mapping is a planar per-polygon fallback; complex curved or organic assets may require authored UVs.
- Texture rendering is diffuse-only; full PBR and normal mapping are not implemented.
- Custom model and texture paths must remain accessible when reopening a saved scene.
- The renderer requires a working OpenGL 3.3 Core context for interactive preview and dataset capture.


## Import Model Normalization

The Scene Editor provides an **Import Normalization** toggle with two modes:

- **AUTO** (default): uniformly scales an imported OBJ/PLY model so its longest axis is 2.0 scene units, then recenters its axis-aligned bounding box at the origin.
- **ORIGINAL**: preserves the model's original coordinates and size.

Normalization is non-destructive: source model files are not modified. The per-object normalization metadata is saved with the scene and applied consistently in the viewport and dataset capture passes (RGB, instance IDs, and depth). The ordinary object transform scale remains independently adjustable. Scene units follow the model coordinate system and are not necessarily meters.
