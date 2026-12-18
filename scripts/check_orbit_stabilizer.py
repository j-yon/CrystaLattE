"""Check |orbit| * |site stabilizer| == |sym ops| at every tabulated Wyckoff coordinate (plus jitter and random
points) for all settings in space_groups_all.json, and count how often the current Wyckoff check raises.

Slow (pure Python, ~20+ min). Run from the repo root: PYTHONPATH=src python scripts/check_orbit_stabilizer.py
"""
import json, numpy as np
from crystalatte.core.space_group import SpaceGroup, SITE_ATOL
d = json.load(open("src/crystalatte/core/space_groups_all.json"))
rng = np.random.default_rng(0)
bad_os, wy_fire, wy_fail, n_pts = [], 0, 0, 0
for key, v in d.items():
    sg = SpaceGroup(v["number"], hall=v["symbol"]["Hall"] if key != str(v["number"]) else None)
    if sg._hall != v["symbol"]["Hall"].strip() and sg.number != v["number"]:
        print("lookup mismatch", key)
    N = len(sg.sym_ops)
    pts = [np.array(c) for w in v["special_wyckoff_positions"].values() for c in w["coordinates"]]
    pts += [p + rng.normal(0, 3e-5, 3) for p in pts[:50]]   # CIF-rounding-like jitter
    pts += list(rng.random((5, 3)))
    for p in pts:
        n_pts += 1
        try:
            orb = sg.get_unique_sym_ops(p)
        except ValueError:
            wy_fail += 1; orb = None
        stab = sg.get_site_symmetry(p)
        uniq = []
        for op in sg.sym_ops:
            im = np.asarray(op.apply(p)) % 1.0
            if not any(np.allclose(((im - s + .5) % 1) - .5, 0, atol=SITE_ATOL) for s in uniq): uniq.append(im)
        if len(uniq) * len(stab) != N:
            bad_os.append((key, p.round(5).tolist(), len(uniq), len(stab), N))
print("points", n_pts, "| orbit*stab != N:", len(bad_os), "| current Wyckoff check raised:", wy_fail)
for b in bad_os[:10]: print(" ", b)
