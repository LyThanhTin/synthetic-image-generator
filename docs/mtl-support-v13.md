# V13 — MTL compatibility notes

## Supported material properties

The OBJ/MTL loader now preserves these classic MTL values on each `MeshData.material_properties`:

- `Ka`, `Kd`, `Ks`, `Ke`
- `Ns`, `Ni`, `d` (stored as `D`), `Tr` (stored as `Tr` and converted to `D = 1 - Tr`), `illum` (stored as `ILLUM`)

## Supported texture-map declarations

The parser recognizes `map_Kd`, `map_Ks`, `map_Ns`, `map_d`, `map_Ke`, `map_Bump`, `bump`, `norm`, `disp`, and `decal`. Common map options such as `-bm`, `-clamp`, `-o`, `-s`, `-t`, `-mm`, `-imfchan`, and `-type` are parsed and retained in `material_properties["map_options"]`.

`map_Kd` continues to feed the current diffuse-texture renderer. Bump/normal/specular/alpha/emissive map paths and options are parsed and preserved as metadata, but are **not yet sampled by the GLSL renderer**. Normal mapping, specular maps, and transparency require a later shader/rendering milestone.

## Path handling

- Relative texture paths are resolved relative to the MTL file.
- Root-looking paths such as `/Maps/foo.png` are treated as MTL-relative when that file exists beside the MTL hierarchy.
- Windows drive-letter paths such as `D:/Folder With Spaces/texture.png` are preserved as absolute paths.
- Common map options are consumed before the remaining filename tokens are joined, allowing unquoted paths containing spaces.

## Current renderer limitation

The renderer still uses the diffuse `Kd` color and `map_Kd` texture. Other parsed values are available on each submesh for future renderer work; this release does not claim full Wavefront MTL or PBR rendering compatibility.
