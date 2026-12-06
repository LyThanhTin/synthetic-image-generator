"""OBJ/MTL loader with per-material submeshes and robust common MTL support.

The loader preserves classic MTL properties and texture-map declarations on each
MeshData. Diffuse maps are consumed by the current renderer; bump/normal and other
maps are retained as metadata for future shader support.
"""
from pathlib import Path, PureWindowsPath
import re
import shlex
import numpy as np
from ..mesh_data import MeshData
from .uv_utils import planar_face_uvs


class OBJLoader:
    def __init__(self, filename):
        self.filename = Path(filename).expanduser().resolve()
        self.positions, self.normals, self.texcoords = [], [], []
        self.material_libraries = []
        self.materials = {}
        self.groups = {}
        self.current_material = "__default__"
        self._face_serial = 0

    def load(self):
        with self.filename.open("r", encoding="utf-8-sig", errors="replace") as file:
            for raw_line in file:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = self._split(line)
                if not parts:
                    continue
                cmd = parts[0].lower()
                if cmd == "v" and len(parts) >= 4:
                    self.positions.append([float(x) for x in parts[1:4]])
                elif cmd == "vn" and len(parts) >= 4:
                    self.normals.append([float(x) for x in parts[1:4]])
                elif cmd == "vt" and len(parts) >= 3:
                    self.texcoords.append([float(x) for x in parts[1:3]])
                elif cmd == "mtllib":
                    # Quoted names with spaces are supported. Multiple libraries
                    # separated by whitespace are also accepted.
                    self.material_libraries.extend(parts[1:])
                elif cmd == "usemtl":
                    self.current_material = " ".join(parts[1:]) if len(parts) > 1 else "__default__"
                elif cmd == "f":
                    self._parse_face(parts[1:])

        self._load_materials()
        submeshes = []
        for name, group in self.groups.items():
            if not group["indices"]:
                continue
            vertices = np.asarray(group["vertices"], np.float32).reshape(-1, 3)
            normals = np.asarray(group["normals"], np.float32).reshape(-1, 3)
            indices = np.asarray(group["indices"], np.uint32)
            if not group["has_normals"]:
                normals = self._compute_normals(vertices, indices)
            mat = self.materials.get(name, self._default_material())
            submeshes.append(MeshData(
                vertices, normals, indices,
                texcoords=np.asarray(group["uvs"], np.float32).reshape(-1, 2),
                texture_path=mat.get("map_kd"),
                material_color=mat.get("Kd", [1, 1, 1]),
                material_name=name,
                material_properties=mat,
            ))
        if not submeshes:
            raise ValueError(f"No faces found in OBJ file: {self.filename}")

        vertices = np.concatenate([m.vertices for m in submeshes])
        normals = np.concatenate([m.normals for m in submeshes])
        uvs = np.concatenate([m.texcoords for m in submeshes])
        indices, offset = [], 0
        for mesh in submeshes:
            indices.extend((mesh.indices + offset).tolist())
            offset += mesh.vertex_count
        return MeshData(vertices, normals, np.asarray(indices, np.uint32), texcoords=uvs, submeshes=submeshes)

    @staticmethod
    def _split(line):
        try:
            return shlex.split(line, comments=True, posix=True)
        except ValueError:
            # Malformed quoting should not make an otherwise useful OBJ unusable.
            return line.split("#", 1)[0].split()

    def _parse_face(self, tokens):
        if len(tokens) < 3:
            return
        group = self.groups.setdefault(self.current_material, {
            "vertices": [], "normals": [], "uvs": [], "indices": [], "map": {}, "has_normals": True
        })
        self._face_serial += 1
        face_refs = []
        for token in tokens:
            refs = token.split("/")
            vi = self._resolve(int(refs[0]), len(self.positions))
            ti = self._resolve(int(refs[1]), len(self.texcoords)) if len(refs) > 1 and refs[1] else None
            ni = self._resolve(int(refs[2]), len(self.normals)) if len(refs) > 2 and refs[2] else None
            face_refs.append((vi, ti, ni))

        # If a face has no complete UV set, generate a separate planar UV layout
        # for that face. The face id in the vertex key prevents UV seams from
        # being accidentally welded across adjacent polygons.
        has_face_uvs = all(ti is not None for _, ti, _ in face_refs)
        face_positions = np.asarray([self.positions[vi] for vi, _, _ in face_refs], dtype=np.float32)
        generated_uvs = None if has_face_uvs else planar_face_uvs(face_positions)

        face = []
        for corner, (vi, ti, ni) in enumerate(face_refs):
            uv = self.texcoords[ti] if has_face_uvs else generated_uvs[corner]
            key = (vi, ti, ni) if has_face_uvs else (vi, None, ni, self._face_serial)
            if key not in group["map"]:
                group["map"][key] = len(group["vertices"])
                group["vertices"].append(self.positions[vi])
                group["uvs"].append(uv)
                if ni is None:
                    group["has_normals"] = False
                group["normals"].append(self.normals[ni] if ni is not None else [0, 0, 0])
            face.append(group["map"][key])
        for i in range(1, len(face) - 1):
            group["indices"].extend((face[0], face[i], face[i + 1]))

    def _load_materials(self):
        for library in self.material_libraries:
            mtl_path = self._resolve_library_path(library)
            if mtl_path is None or not mtl_path.is_file():
                continue
            current = None
            for raw in mtl_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = self._split(line)
                if not parts:
                    continue
                command = parts[0].lower()
                args = parts[1:]
                if command == "newmtl":
                    current = " ".join(args)
                    self.materials[current] = self._default_material()
                    continue
                if current is None:
                    continue
                if command in {"ka", "kd", "ks", "ke"} and len(args) >= 3:
                    canonical = {"ka": "Ka", "kd": "Kd", "ks": "Ks", "ke": "Ke"}[command]
                    self.materials[current][canonical] = self._float_values(args[:3])
                elif command in {"ns", "ni", "d", "tr", "illum"} and args:
                    try:
                        canonical = {"ns": "Ns", "ni": "Ni", "d": "D", "tr": "Tr", "illum": "ILLUM"}[command]
                        self.materials[current][canonical] = float(args[0])
                        if command == "tr":
                            self.materials[current]["D"] = 1.0 - float(args[0])
                    except ValueError:
                        pass
                elif command in {"map_kd", "map_ks", "map_ns", "map_d", "map_ke", "map_bump", "bump", "norm", "disp", "decal"}:
                    parsed = self._parse_map_statement(args)
                    if parsed is None:
                        continue
                    options, filename = parsed
                    resolved = self._resolve_texture_path(filename, mtl_path.parent)
                    key = command.lower()
                    self.materials[current][key] = str(resolved) if resolved else filename
                    self.materials[current].setdefault("map_options", {})[key] = options
                    if key in {"map_bump", "bump"} and "bm" in options:
                        self.materials[current]["bump_multiplier"] = float(options["bm"])

    @staticmethod
    def _default_material():
        return {
            "Ka": [0.0, 0.0, 0.0], "Kd": [1.0, 1.0, 1.0],
            "Ks": [0.0, 0.0, 0.0], "Ke": [0.0, 0.0, 0.0],
            "Ns": 0.0, "Ni": 1.0, "D": 1.0, "ILLUM": 0,
            "map_options": {},
        }

    @staticmethod
    def _float_values(values):
        try:
            return [float(v) for v in values]
        except ValueError:
            return [1.0, 1.0, 1.0]

    @staticmethod
    def _parse_map_statement(args):
        """Return (options, filename), consuming standard MTL map options.

        -o/-s/-t accept one to three numeric values. Other common options have
        fixed arity. The remaining tokens are joined so unquoted Windows paths
        containing spaces remain usable.
        """
        options = {}
        i = 0
        fixed_arity = {
            "-blendu": 1, "-blendv": 1, "-boost": 1, "-mm": 2,
            "-texres": 1, "-clamp": 1, "-bm": 1, "-imfchan": 1,
            "-type": 1, "-cc": 1, "-colorspace": 1,
        }
        vector_options = {"-o", "-s", "-t"}
        while i < len(args) and args[i].startswith("-"):
            option = args[i].lower()
            i += 1
            if option in vector_options:
                values = []
                while i < len(args) and len(values) < 3 and OBJLoader._is_float(args[i]):
                    values.append(float(args[i])); i += 1
                options[option[1:]] = values
            else:
                count = fixed_arity.get(option, 1)
                values = args[i:i + count]
                i += len(values)
                options[option[1:]] = values[0] if len(values) == 1 else values
        if i >= len(args):
            return None
        filename = " ".join(args[i:]).strip().strip('"')
        return (options, filename) if filename else None

    @staticmethod
    def _is_float(value):
        try:
            float(value); return True
        except (TypeError, ValueError):
            return False

    def _resolve_library_path(self, library):
        path = Path(library).expanduser()
        if path.is_absolute() and path.is_file():
            return path.resolve()
        # Resolve relative libraries against the OBJ directory first.
        relative = library.lstrip("/\\") if library.startswith(("/", "\\")) else library
        candidates = [(self.filename.parent / relative).resolve(), (self.filename.parent / Path(relative).name).resolve()]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _resolve_texture_path(filename, mtl_directory):
        raw = filename.strip().strip('"')
        # Preserve real absolute paths (including Windows drive-letter paths).
        native = Path(raw).expanduser()
        if native.is_absolute() and native.exists():
            return native.resolve()
        windows = PureWindowsPath(raw)
        if windows.is_absolute():
            # On Windows Path understands the drive path. On non-Windows hosts,
            # retain it as metadata rather than incorrectly joining it to MTL dir.
            if Path(raw).exists():
                return Path(raw).resolve()
            return Path(raw)
        # Some exporters write /Maps/foo.png intending an MTL-relative path.
        relative = raw.lstrip("/\\") if raw.startswith(("/", "\\")) else raw
        candidates = [
            (mtl_directory / relative).resolve(),
            (mtl_directory / Path(relative).name).resolve(),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    @staticmethod
    def _resolve(index, size):
        value = index - 1 if index > 0 else size + index
        if value < 0 or value >= size:
            raise ValueError(f"OBJ index {index} out of range (size={size})")
        return value

    @staticmethod
    def _compute_normals(vertices, indices):
        out = np.zeros_like(vertices)
        for i in range(0, len(indices), 3):
            a, b, c = map(int, indices[i:i + 3])
            normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            length = np.linalg.norm(normal)
            if length > 1e-8:
                normal /= length
            out[[a, b, c]] += normal
        lengths = np.linalg.norm(out, axis=1, keepdims=True)
        lengths[lengths < 1e-8] = 1
        return out / lengths


def load_obj(filename):
    return OBJLoader(filename).load()
