"""DED-70 pad / cymbal shapes from the kit CAD (Onshape export ~/Downloads/drum.step, 2026-12-09).

  python sim/ded70_cad.py [path/to/drum.step]      # (re)extract -> sim/assets/ded70_cad/{pad,cymbal}.stl, dims.json

The CAD's own layout is NOT used (the kit is moved around; the camera tags give each piece's pose, robot/kit_locate.py).
Only the two part shapes are taken, each re-framed so that the origin is the playing-surface centre and +z its normal
(the frame the tags measure): the pad's mesh head, the cymbal's top surface.
Finding (2026-12-09): the pad rim stands ~25 mm ABOVE the mesh head (the old sim pad had the rim level with the head),
so a flat stick crossing the near rim hits it ("touched the rim" while teaching, 2026-12-08).
Used by sim/ded70.py when KIT_DRUM_MESH=cad (default off: E4 geometry unchanged).
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "assets" / "ded70_cad"
STEP = Path.home() / "Downloads" / "drum.step"
FACES = {"pad": 624, "cymbal": 1538}       # triangle count of each part type in the export (identifies the parts)


def extract(step=STEP):
    import tempfile

    import cascadio
    import trimesh
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        glb = Path(td) / "kit.glb"
        cascadio.step_to_glb(str(step), str(glb), tol_linear=0.5, tol_angular=0.3)
        S = trimesh.load(str(glb))
        parts = {}
        for name in S.graph.nodes_geometry:
            T, g = S.graph[name]
            m = S.geometry[g].copy()
            m.apply_transform(T)
            parts.setdefault(len(m.faces), []).append(m)
    dims = {}
    for kind in FACES:
        cands = [ms for n, ms in parts.items() if abs(n - FACES[kind]) / FACES[kind] < 0.5 and
                 (np.ptp(ms[0].vertices[:, :2], 0).min() > 0.18)]
        m = [x for x in cands[0] if abs(x.facets_normal[np.argmax(x.facets_area)][2]) > 0.99][0]   # an untilted one
        c = m.bounds.mean(0)
        r = np.linalg.norm(m.vertices[:, :2] - c[:2], axis=1)
        z = m.vertices[:, 2]
        if kind == "pad":
            head_r = 0.075
            top = z[r < head_r].max()                         # mesh head
            rim_in, rim_out = r[(z > top + 0.01)].min(), r.max()
            d = dict(head_r=float(head_r + 0.008), rim_in=float(rim_in), rim_out=float(rim_out),
                     rim_h=float(z.max() - top), depth=float(top - z.min()))
        else:
            top = z[(r > 0.08)].max()                         # playing surface (outside the bell nut)
            d = dict(radius=float(r.max()), thick=float(top - z[r > 0.08].min()), nut_r=float(r[z > top + 0.01].max()),
                     nut_h=float(z.max() - top))
        m.apply_translation([-c[0], -c[1], -top])
        m.export(OUT / f"{kind}.stl")
        dims[kind] = {k: round(v, 4) for k, v in d.items()}
    dims["source"] = str(step)
    (OUT / "dims.json").write_text(json.dumps(dims, indent=1))
    return dims


def dims():
    p = OUT / "dims.json"
    return json.loads(p.read_text()) if p.exists() else extract()


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1]) if len(sys.argv) > 1 else STEP), indent=1))
