# Automatic UV Mapping

The asset loaders preserve usable authored UV coordinates and generate planar UVs when they are absent or incomplete.

## OBJ behavior

- Existing `vt` texture coordinates are used for faces that provide a complete UV set.
- Faces without a complete UV set receive generated planar coordinates.
- Polygon vertices are split where necessary so each polygon can have an independent UV layout.

## PLY behavior

- Per-vertex UV property pairs `u/v`, `s/t`, and `texture_u/texture_v` are recognized.
- If no supported per-vertex UV pair exists, the loader generates planar UV coordinates independently for each polygon.
- Vertices are duplicated as needed to give each polygon an independent UV layout.
- PLY vertex RGB colors are copied when vertices are duplicated.

## Projection

Each polygon is projected onto its dominant plane. The two coordinate axes least aligned with the face normal are used, and the resulting coordinates are normalized to the `[0, 1]` range independently for that polygon.

This works well for simple planar geometry such as a cube. It is not a full UV-unwrapping algorithm for complex curved or organic meshes; seams, inconsistent scale, and texture stretching may occur.

## Compatibility

The public loader interfaces and `MeshData` representation are retained. Authored UVs take precedence where usable. Automatic UV generation is a fallback, not a replacement for professionally authored UV layouts.
