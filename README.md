# Synthetic Image Generator

A Python / Modern OpenGL application for generating synthetic RGB images and ground-truth annotations for object detection, instance segmentation, and monocular depth estimation.

## Project status

- [ ] Milestone 0: initialize the app and render a basic 3D object through the integrated graphics utilities
- [ ] Milestone 1: validate and integrate external OBJ / PLY loading
- [ ] Milestones 2–6: scene management, rendering passes, ground truth, export, UI and integration

## Requirements

- Python 3.12 recommended
- Desktop environment with an OpenGL 3.3 Core-capable graphics driver
- Windows, Linux, or macOS with a working GLFW/OpenGL setup

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.main
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Setup (Linux / macOS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.main
```

A graphical desktop session is required; a headless terminal without an OpenGL context/display is not sufficient for the interactive renderer.

## Repository structure

```text
synthetic-image-generator/
├── assets/                  # Input models, textures and materials
│   ├── models/              # Sample cube.obj and cube.ply
│   ├── textures/
│   └── materials/
├── cglibs/                  # Graphics helper library
├── config/                  # Runtime configuration
├── data/
│   ├── generated/           # Generated dataset (not committed)
│   └── samples/             # Small sample inputs/outputs
├── docs/                    # Architecture, setup, progress notes
├── src/
│   ├── assets/              # Asset model representation and import pipeline
│   │   └── loaders/         # OBJ / PLY loader source, to be validated/adapted
│   ├── scene/               # Scene graph, object instances, camera and lighting
│   ├── renderer/            # OpenGL renderer, shaders, framebuffers and render passes
│   ├── ground_truth/        # Bounding boxes, instance masks and depth maps
│   ├── dataset/             # COCO / YOLO / image and metadata export
│   ├── ui/                  # User-facing controls and preview
│   ├── utils/               # Shared utilities
│   └── main.py              # Application entry point
├── tests/                   # Automated tests
├── requirements.txt
├── .gitignore
└── README.md
```

## Development principles

- Keep scene data and CPU-side mesh data separate from OpenGL/GPU resources.
- Keep all OpenGL calls inside renderer-facing code and only after a valid context exists.
- Use `cglibs` as a permitted helper library, not as a black-box dataset generator.
- Generate RGB and annotation outputs from the same scene/camera state.
- Do not commit virtual environments, caches, or large generated datasets.

## Next step

Complete Milestone 0 by wiring `cglibs` into the application and rendering a basic 3D cube. Then validate the copied OBJ and PLY parsers as part of Milestone 1.
