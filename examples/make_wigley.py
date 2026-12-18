"""Generate a closed Wigley hull STL (a standard CFD benchmark) for testing hullfoam.

    y(x, z) = B/2 * (1 - (2x/L)^2) * (1 - (z/T)^2)     for -T <= z <= 0
    wall-sided above the waterline up to the deck, deck closed flat.

The file is written the way Fusion 360 exports by default: millimetres, Y up, bow toward +X.
The standard ITTC Wigley form is L/B = 10, B/T = 1.6 (Cb = 4/9).

    python examples/make_wigley.py --length 1.0 --beam 0.1 --draft 0.0625 -o hulls/wigley.stl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hullfoam.stlio import write_stl  # noqa: E402


def wigley(length: float, beam: float, draft: float, freeboard: float, nx: int = 121, nz: int = 41):
    xi = 0.5 * (1 - np.cos(np.linspace(0, np.pi, nx)))           # cosine spacing toward the ends
    x = (xi - 0.5) * length
    nzw = int(nz * draft / (draft + freeboard)) + 2
    zs = np.concatenate([np.linspace(-draft, 0.0, nzw), np.linspace(0.0, freeboard, nz - nzw + 1)[1:]])
    X, Z = np.meshgrid(x, zs, indexing="ij")
    Y = 0.5 * beam * (1 - (2 * X / length) ** 2) * (1 - (np.minimum(Z, 0.0) / draft) ** 2)

    tris = []
    for side in (1.0, -1.0):
        P = np.stack([X, side * Y, Z], axis=-1)
        for i in range(nx - 1):
            for k in range(len(zs) - 1):
                a, b, c, d = P[i, k], P[i + 1, k], P[i + 1, k + 1], P[i, k + 1]
                quad = [(a, c, b), (a, d, c)] if side > 0 else [(a, b, c), (a, c, d)]  # outward normals
                tris.extend(quad)
    # Deck
    top = len(zs) - 1
    for i in range(nx - 1):
        s0, s1 = np.array([X[i, top], Y[i, top], freeboard]), np.array([X[i + 1, top], Y[i + 1, top], freeboard])
        p0, p1 = s0 * [1, -1, 1], s1 * [1, -1, 1]
        tris.extend([(s0, p1, s1), (s0, p0, p1)])
    t = np.array(tris)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    on_centreplane = np.abs(t[:, :, 1]).max(axis=1) < 1e-12   # zero-thickness corner fins
    return t[(area > 1e-14) & ~on_centreplane]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=float, default=1.0, help="waterline length [m]")
    ap.add_argument("--beam", type=float, default=0.1, help="waterline beam [m]")
    ap.add_argument("--draft", type=float, default=0.0625, help="design draft [m]")
    ap.add_argument("--freeboard", type=float, default=None, help="height of deck above waterline [m]")
    ap.add_argument("-o", "--output", default="hulls/wigley.stl")
    a = ap.parse_args()
    fb = a.freeboard if a.freeboard is not None else max(0.08 * a.length, a.draft)
    t = wigley(a.length, a.beam, a.draft, fb)
    # Hull frame (x fwd, y port, z up) -> Fusion-style model frame (X fwd, Y up, Z starboard), in mm.
    model = np.stack([t[..., 0], t[..., 2], -t[..., 1]], axis=-1) * 1000.0
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_stl(out, model, name="wigley")
    vol = (4 / 9) * a.length * a.beam * a.draft
    print(f"wrote {out}: {len(t)} triangles; design displacement volume {vol:.6g} m^3 "
          f"(= {vol * 999.1:.4g} kg in fresh water at 15 C)")


if __name__ == "__main__":
    main()
