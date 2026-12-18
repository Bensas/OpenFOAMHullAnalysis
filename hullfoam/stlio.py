"""Minimal STL reader/writer (ASCII and binary) returning triangles as an (N, 3, 3) float array."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def read_stl(path: str | Path) -> np.ndarray:
    """Read an ASCII or binary STL file. Returns triangles with shape (N, 3, 3)."""
    suffix = Path(path).suffix.lower()
    if suffix in (".f3d", ".f3z", ".step", ".stp", ".iges", ".igs"):
        raise ValueError(
            f"{path}: {suffix} files cannot be read directly. Export the hull body as STL "
            "(Fusion 360: right-click the body > Save As Mesh > STL, binary, refinement High)."
        )
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError(f"{path}: file too small to be an STL")

    # Binary STL: 80-byte header + uint32 count + 50 bytes per triangle. Some binary
    # files start with "solid" too, so trust the size check before the keyword.
    (n_tri,) = struct.unpack_from("<I", data, 80)
    if len(data) == 84 + 50 * n_tri:
        rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        tris = np.frombuffer(data, dtype=rec, count=n_tri, offset=84)["v"]
        return tris.astype(np.float64)

    text = data.decode("ascii", errors="replace")
    if not text.lstrip().lower().startswith("solid"):
        raise ValueError(f"{path}: not a recognisable ASCII or binary STL")
    verts = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == "vertex":
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not verts or len(verts) % 3:
        raise ValueError(f"{path}: malformed ASCII STL ({len(verts)} vertices)")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def write_stl(path: str | Path, tris: np.ndarray, name: str = "hull", binary: bool = True) -> None:
    """Write triangles (N, 3, 3) to an STL file."""
    tris = np.asarray(tris, dtype=np.float64)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lens, out=np.zeros_like(normals), where=lens > 0)

    path = Path(path)
    if binary:
        rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        arr = np.zeros(len(tris), dtype=rec)
        arr["n"] = normals
        arr["v"] = tris
        header = f"binary STL {name}".encode("ascii")[:80].ljust(80, b" ")
        with path.open("wb") as fh:
            fh.write(header)
            fh.write(struct.pack("<I", len(tris)))
            fh.write(arr.tobytes())
        return

    with path.open("w") as fh:
        fh.write(f"solid {name}\n")
        for n, t in zip(normals, tris):
            fh.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n    outer loop\n")
            for v in t:
                fh.write(f"      vertex {v[0]:.9e} {v[1]:.9e} {v[2]:.9e}\n")
            fh.write("    endloop\n  endfacet\n")
        fh.write(f"endsolid {name}\n")
