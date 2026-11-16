# Architecture and module responsibilities

1. **Asset Management (`src/assets/`)**: CPU-side mesh representation, OBJ/PLY parsing, validation, and asset metadata.
2. **Scene Management (`src/scene/`)**: scene configuration, object instances, transforms, camera and lighting.
3. **Rendering Engine (`src/renderer/`)**: OpenGL context-facing renderer, GLSL programs, framebuffer objects, and RGB / instance-ID / depth passes.
4. **Ground Truth (`src/ground_truth/`)**: bounding boxes, per-instance masks, and depth-map processing.
5. **Dataset Export (`src/dataset/`)**: image writing, COCO/YOLO annotations, metadata, and naming conventions.
6. **UI (`src/ui/`)**: scene configuration, preview and generation controls.

`cglibs/` contains the course-provided graphics utilities. It is an implementation dependency, not a replacement for the project modules.

## Data flow

3D assets + scene configuration -> scene state -> OpenGL render passes -> RGB / instance ID / depth buffers -> annotation generation -> dataset export.
