# PLY Texture and UV Support

PLY meshes can use vertex colors and supported per-vertex texture coordinates.

## Recognized UV properties

The loader recognizes these per-vertex property pairs:

- `u` and `v`
- `s` and `t`
- `texture_u` and `texture_v`

Both ASCII and binary PLY records use the same property parsing path.

## PLY files without UV coordinates

When a PLY mesh has no supported per-vertex UV pair, the loader generates planar UV coordinates independently for each polygon. Polygon vertices are duplicated as needed so each face can have its own UV layout. Vertex RGB colors are copied to the duplicated vertices.

A manual diffuse texture can therefore be applied to many simple PLY meshes even when the original file does not contain UVs.

## Limitations

- Face-level UV lists and nonstandard UV property layouts are not currently supported.
- Automatic UV generation is planar per polygon, not a general-purpose UV unwrapping algorithm.
- PLY material libraries, normal maps, and PBR maps are not implemented.
