# Texture Import and Rendering

## Automatic OBJ/MTL texture loading

- OBJ files can provide texture coordinates through `vt`.
- OBJ files can reference MTL files through `mtllib`.
- A valid diffuse map declared with `map_Kd` is loaded automatically when its path resolves.
- Models without a usable diffuse map use their MTL `Kd`, editor base color, or available vertex colors as applicable.
- The current renderer uses diffuse texture sampling; this is not a full PBR material system.

Keep the OBJ, MTL, and referenced image files in their relative folder structure. Example:

```text
asset/
  model.obj
  model.mtl
  textures/
    albedo.png
```

## Manual Import Texture

In Scene Mode, select an object and choose **IMPORT TEXTURE...**.

Supported image formats include PNG, JPG/JPEG, BMP, and TGA, subject to Pillow decoder support. The selected image is applied as a diffuse override to the selected model instance and stored in scene YAML metadata as `texture_override_path`. The source OBJ/MTL is not modified.

Keep the referenced image available at the stored path when reopening the scene.

## UV coordinates and automatic UV mapping

- Authored OBJ `vt` coordinates are used where the face supplies a complete UV set.
- PLY per-vertex UV properties named `u/v`, `s/t`, or `texture_u/texture_v` are recognized.
- If usable UVs are absent, the asset loaders generate planar UVs independently per polygon.
- Polygon vertices are split as needed so adjacent faces can have independent UV layouts.
- PLY vertex RGB values are preserved when vertices are duplicated for UV generation.

Automatic mapping is a fallback for simple planar geometry. It is not a general UV-unwrapping solution for complex curved or organic meshes. See [Automatic UV Mapping](automatic-uv-mapping.md).

## Lit rendering

For textured materials, the diffuse texture RGB is used as the albedo without multiplying by the MTL `Kd` or editor base-color tint. Ambient and diffuse lighting modulate brightness using a neutral scalar, and specular contribution is a neutral white highlight.

This is not physically based rendering and Lit Preview does not preserve exact source texture pixel values. Use Texture Preview to inspect the source image colors.

## Current limitations

- One manually selected diffuse texture is applied across the selected model instance's UV-mapped geometry.
- No normal mapping, metallic/roughness maps, full PBR, or advanced alpha/transparency workflow.
- Complex models may need authored UVs or manual UV preparation for good texture quality.
