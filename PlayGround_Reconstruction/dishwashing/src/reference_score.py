"""Project plate centres from this rollout at the manually marked frames."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from marks import turns


def write_tracks(root):
    points = json.loads((root / "observations.json").read_text())
    with np.load(root / "take.npz") as take, np.load(root / "pose.npz") as camera:
        centres = take["objects"][:, :, :3]
        K, R, C = camera["K"], camera["R"], camera["C"]

    with (root / "tracks.csv").open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["plate", "frame", "ref_u", "ref_v", "sim_u", "sim_v", "error_px", "held_out"])
        for j, observations in enumerate(points):
            for k, u, v in observations:
                p = K @ R[k] @ (centres[k, j] - C[k])
                x, y = p[:2] / p[2]
                held_out = (k - round(turns[j])) % 3 == 0
                out.writerow([j + 1, k, u, v, x, y, np.hypot(x - u, y - v), held_out])


if __name__ == "__main__":
    write_tracks(Path(sys.argv[1]))
