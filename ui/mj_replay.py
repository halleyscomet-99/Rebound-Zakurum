"""MuJoCo native viewer that replays a simulation recorded by ui/pipeline_demo.py.

Polls a control file (JSON: mjb, npz, t_start, speed). The viewer shows frame i of the recording at
sim time (wall_now - t_start) * speed, so it stays in step with the note highway in the control panel.
  python ui/mj_replay.py <control.json>
"""
import json
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np


def main():
    ctl = sys.argv[1]
    cfg = json.load(open(ctl))
    m = mujoco.MjModel.from_binary_path(cfg["mjb"])
    d = mujoco.MjData(m)
    rec, rec_path, mtime = None, None, 0
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = cfg.get("lookat", [0.3, 0.15, 0.35])
        v.cam.distance, v.cam.azimuth, v.cam.elevation = cfg.get("cam", [0.9, -90, -10])
        while v.is_running():
            if os.path.getmtime(ctl) != mtime:
                mtime = os.path.getmtime(ctl)
                cfg = json.load(open(ctl))                 # a new model = the panel restarts this process
            if cfg["npz"] != rec_path:
                rec_path = cfg["npz"]
                z = np.load(rec_path)
                rec = (z["t"], z["qpos"])
            t, qpos = rec
            tt = (time.time() - cfg["t_start"]) * cfg["speed"]
            i = int(np.clip(np.searchsorted(t, tt), 0, len(t) - 1))
            d.qpos[:] = qpos[i]
            mujoco.mj_forward(m, d)
            v.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
