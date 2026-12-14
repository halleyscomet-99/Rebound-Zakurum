"""Evaluate saved EDGE checkpoints without retraining: guidance weight x sampling seed (x pinned root).

  python motion/sample_edge.py --ckpt motion/out/edge/18_55_20_aligned_pilot_18_55_20.pt --guidance 1 2 3 --seeds 0 1 2
Each checkpoint is evaluated on its held-out take (the fold is the file-name prefix) with aligned audio.
--pin-root also scores every sample with the Hips position fixed at the seat (0 = take centre, as the training target
of a seated drummer); the rotations are unchanged.
Out: analysis/report/edge/sample_sweep<tag>.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "motion"))
import train_bilstm as tb  # noqa: E402
import train_edge as te  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--guidance", nargs="+", type=float, default=[1.0, 2.0, 3.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--pin-root", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import pandas as pd
    D = tb.load()
    rows = []
    for ck in a.ckpt:
        z = torch.load(ck, map_location=te.DEV, weights_only=False)
        fold = Path(ck).name[:8]
        nm = z["norm"]
        net = te.EDGE(d_audio=len(nm["a_mu"]), **nm["cfg"]).to(te.DEV).eval()
        net.load_state_dict(z["state"])
        diff = te.Diffusion()
        for g in a.guidance:
            for s in a.seeds:
                tic = time.time()
                args = argparse.Namespace(sample_steps=a.sample_steps, guidance=g)
                pred = te.generate(net, diff, nm, D[fold]["audio"], args, s)
                variants = [("free", pred)]
                if a.pin_root:
                    q = pred.copy()
                    q[:, :3] = 0.0
                    variants.append(("pinned", q))
                for root, p in variants:
                    r = dict(ckpt=Path(ck).stem, fold=fold, guidance=g, seed=s, root=root,
                             **tb.evaluate(D, fold, p), sample_s=round(time.time() - tic))
                    rows.append(r)
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                           if k in ("fold", "guidance", "seed", "root", "hand_mm", "rot_deg", "hit_F", "bas",
                                    "vel_corr", "speed_ratio", "jerk_ratio")}, flush=True)
                pd.DataFrame(rows).to_csv(te.OUT / f"sample_sweep{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
