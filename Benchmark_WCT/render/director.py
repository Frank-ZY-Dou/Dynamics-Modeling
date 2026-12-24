#!/usr/bin/env python3
"""Where the cameras stand for the film of a recorded chase: director.py SCENE_DIR OUT.json [--draw PLAN.png] [options]

A scene folder is what render/export_scene.py writes.  The film is cut from tripod cameras that stand in the hall, a few
metres from the robots, each for a few seconds; an operator at each one turns and zooms it so that both robots stay in
the picture (render/venue.py, camera_path).  This script chooses where they stand and when the film cuts:

1. candidates: places inside the boundary walls at four heights from 0.75 to 2.6 m, and higher places on the open south
   side, none closer than 0.4 m to a board;
2. for every candidate and every fifth state: how much of each robot it sees past the boards and the tubes (eight points
   of the body), how tall the smaller robot is in the picture, whether they run towards it, how fast it has to turn;
3. the cut that scores best over the whole game (dynamic programming over where a shot ends and which camera took it):
   shots of 2.4 to 7 s, a price for every cut and a higher one for a cut between two cameras that look alike.  The first
   shot is a short one from the open side, to show where we are.

Nothing here changes what is shown: every frame is still one recorded state.  The result goes to
`render/venue.py --shots`.  Numpy only, and Pillow for --draw; a game of 26 s takes about five minutes on one core.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BODY = np.array([(0, 0, -0.68), (0.10, 0, -0.35), (-0.10, 0, -0.35), (0, 0, 0), (0.12, 0, 0.25), (-0.12, 0, 0.25), (0, 0, 0.30), (0, 0, 0.50)])   # from the root
ROOT, TALL, SENSOR, STEP = 0.79, 1.45, 36.0, 5


def boxes_of(scene):
    """Centres, half sizes and turns (world from box) of the boards that hide what is behind them."""
    b = [p for p in scene["arena"] if p["kind"] == "box" and p["role"] == "part"]
    return np.array([p["at"] for p in b]), np.array([p["size"] for p in b]), np.array([np.array(p["turn"]).reshape(3, 3) for p in b])


def hidden(eye, points, at, half, turn):
    """For each point: does a board stand between the eye and it?"""
    o = np.einsum("bji,bj->bi", turn, eye[None] - at)                         # the eye in every box's frame: B, 3
    d = np.einsum("bji,pj->pbi", turn, points - eye)                          # the ray's direction there: P, B, 3
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (-half[None] - o[None]) / d, (half[None] - o[None]) / d
    enter, leave = np.nanmax(np.minimum(t0, t1), axis=-1), np.nanmin(np.maximum(t0, t1), axis=-1)
    return ((leave > np.maximum(enter, 0.02)) & (enter < 0.97)).any(axis=1)


def tubes_of(scene):
    """Ends and radii of the arena's tubes: they hide little, but a robot behind a rack of them is hard to read."""
    t = [p for p in scene["arena"] if p["kind"] == "capsule" and p["role"] == "part"]
    axis = np.array([np.array(p["turn"]).reshape(3, 3)[:, 2] * p["size"][1] for p in t])
    at = np.array([p["at"] for p in t])
    return at - axis, at + axis, np.array([p["size"][0] for p in t])


def crossed(eye, points, a, b, radius):
    """For each point: does a tube cross the line from the eye to it?"""
    u, v, w = (points - eye)[:, None], (b - a)[None], (eye - a)[None]
    uu, uv, vv = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1)
    uw, vw = (u * w).sum(-1), (v * w).sum(-1)
    s = np.clip((uv * vw - vv * uw) / np.maximum(uu * vv - uv * uv, 1e-9), 0.02, 0.97)
    t = np.clip((uv * s + vw) / np.maximum(vv, 1e-9), 0, 1)
    return (np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1) < radius[None]).any(axis=1)


def room(eye, at, half, turn):
    """Distance from a point to the nearest board."""
    o = np.abs(np.einsum("bji,bj->bi", turn, eye[None] - at)) - half
    return float(np.linalg.norm(np.maximum(o, 0), axis=1).min())


def operator(at, eye, fps, settle, least, widest=33.0):
    """Aim and focal length for every state, as render/venue.py's camera_path gives them for a camera at `eye`.
    `at`: states x 2 robots x 2.  Returns rows (azimuth, elevation, focal length in mm)."""
    corners = np.array([(dx, dy, z) for dx, dy in ((-0.55, 0.0), (0.55, 0.0), (0.0, -0.55), (0.0, 0.55)) for z in (0.0, TALL)])
    p = np.concatenate([at, np.zeros((*at.shape[:2], 1))], axis=2)[:, :, None, :] + corners[None, None]          # N, 2, 8, 3
    d = p.reshape(len(at), -1, 3) - eye
    az, el = np.arctan2(d[..., 0], d[..., 1]), np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))
    mid = np.arctan2(np.sin(az).mean(axis=1), np.cos(az).mean(axis=1))        # the robots may stand either side of north
    az = mid[:, None] + (az - mid[:, None] + math.pi) % (2 * math.pi) - math.pi
    wide, tall = az.max(axis=1) - az.min(axis=1), el.max(axis=1) - el.min(axis=1)
    half = np.maximum(np.maximum(0.5 * wide / 0.76, 0.5 * tall * (16 / 9) / 0.58), math.radians(least))
    rows = np.column_stack([np.unwrap(0.5 * (az.max(axis=1) + az.min(axis=1))), 0.5 * (el.max(axis=1) + el.min(axis=1)) + 0.10 * half,
                            np.log(18.0 / np.tan(np.minimum(half, math.radians(widest))))])
    spread = settle * fps
    weight = np.exp(-0.5 * (np.arange(-int(3 * spread), int(3 * spread) + 1) / spread) ** 2)
    weight /= weight.sum()
    pad = len(weight) // 2
    smooth = np.column_stack([np.convolve(np.pad(rows[:, i], pad, mode="edge"), weight, mode="valid") for i in range(3)])
    need = np.lib.stride_tricks.sliding_window_view(np.pad(rows[:, 2], (fps // 2, fps - 1), mode="edge"), fps // 2 + fps).min(axis=1)     # zooming in lags behind zooming out
    smooth[:, 2] = np.convolve(np.pad(np.minimum(smooth[:, 2], need), pad, mode="edge"), weight, mode="valid")
    return np.column_stack([smooth[:, :2], np.exp(smooth[:, 2])]), half


def seen_at(views, eye, points):
    """Where a camera's picture shows world points: (x, y) in picture widths from its middle, and the depth."""
    az, el, focal = views[:, 0], views[:, 1], views[:, 2]
    forward = np.column_stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    right = np.column_stack([np.cos(az), -np.sin(az), np.zeros_like(az)])
    up = np.cross(right, forward)
    d = points - eye
    depth = np.einsum("n...j,nj->n...", d, forward) if d.ndim == 2 else np.einsum("npj,nj->np", d, forward)
    x = np.einsum("npj,nj->np", d, right) / depth * (focal / SENSOR)[:, None]
    y = np.einsum("npj,nj->np", d, up) / depth * (focal / SENSOR)[:, None]
    return x, y, depth


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--draw", type=Path)
    ap.add_argument("--states", help="first:last state of the film; default: all")
    ap.add_argument("--cut", type=float, default=0.16, help="what a cut costs")
    ap.add_argument("--shortest", type=float, default=2.4)
    ap.add_argument("--longest", type=float, default=7.0)
    ap.add_argument("--settle", type=float, default=0.55, help="how slowly the operator follows, in seconds")
    ap.add_argument("--least", type=float, default=7.0, help="the longest lens, as half of its angle of view in degrees")
    ap.add_argument("--opening", type=float, default=3.6, help="the first shot is from the open side of the hall and at most this long: it shows where we are")
    ap.add_argument("--tubes", type=float, default=0.35, help="how much of a robot a tube in front of it hides, for the score")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    scene = json.loads((args.scene / "scene.json").read_text())
    fps, rows = scene["fps"], scene["screen"]
    first, last = (int(v) for v in args.states.split(":")) if args.states else (0, len(rows))
    at_all = np.array([r["at"] for r in rows], float)                         # states, 2, 2
    at = at_all[first:last]
    n = len(at)
    k = min(6, n - 1)
    vel = np.zeros_like(at)
    vel[k:] = (at[k:] - at[:-k]) * fps / k
    vel[:k] = vel[k]
    speed = np.linalg.norm(vel, axis=2)
    way = vel / np.maximum(speed[..., None], 1e-6)
    box_at, box_half, box_turn = boxes_of(scene)
    tube_a, tube_b, tube_r = tubes_of(scene)
    hx, hy = scene.get("half", (6.0, 6.0))
    walls = [p for p in scene["arena"] if p["role"] == "wall"]
    reach = min(abs(p["at"][0 if p["size"][0] < p["size"][1] else 1]) - 0.05 for p in walls) - 0.30 if walls else max(hx, hy) + 0.7

    # ---- candidates
    rng, eyes = np.random.default_rng(args.seed), []
    for x in np.arange(-reach, reach + 1e-6, 0.55):
        for y in np.arange(-reach, reach + 1e-6, 0.55):
            for z in (0.75, 1.25, 1.75, 2.6):
                eyes.append((x + rng.uniform(-0.12, 0.12), y + rng.uniform(-0.12, 0.12), z))
    south = any(p["at"][1] < -hy for p in walls)
    outside = len(eyes)
    for x in np.arange(-hx - 2.0, hx + 2.01, 1.6):                              # the open south side
        for y in (-hy - 2.0, -hy - 3.5, -hy - 5.0):
            for z in (1.6, 3.0, 5.0):
                eyes.append((x, y, z))
    eyes = [(e, k >= outside) for k, e in enumerate(eyes)]
    eyes = [(e, o) for e, o in eyes if room(np.array(e), box_at, box_half, box_turn) >= 0.40]
    from_south, eyes = np.array([o for _, o in eyes]), np.array([e for e, _ in eyes])
    idx = np.arange(0, n, STEP)
    m, s = len(eyes), len(idx)
    score, vis, size, azim, wide_ok = np.zeros((m, s)), np.zeros((m, s)), np.zeros((m, s)), np.zeros((m, s)), np.zeros((m, s), bool)
    pts = np.concatenate([at[idx], np.full((s, 2, 1), ROOT)], axis=2)[:, :, None, :] + BODY[None, None]              # s, 2, 8, 3
    for c, eye in enumerate(eyes):
        views, half = operator(at, eye, fps, args.settle, args.least)
        hid = hidden(eye, pts.reshape(-1, 3), box_at, box_half, box_turn).reshape(s, 2, len(BODY))
        bars = crossed(eye, pts.reshape(-1, 3), tube_a, tube_b, tube_r).reshape(s, 2, len(BODY)) if args.tubes > 0 else np.zeros_like(hid)
        v = 1.0 - np.maximum(hid, args.tubes * bars).mean(axis=2)                # s, 2
        x, y, depth = seen_at(views[idx], eye, pts.reshape(s, -1, 3))
        inside = ((np.abs(x) < 0.47) & (np.abs(y) < 0.47 * 9 / 16) & (depth > 0.8)).reshape(s, 2, len(BODY)).mean(axis=2)
        d = np.linalg.norm(np.concatenate([at[idx], np.full((s, 2, 1), ROOT)], axis=2) - eye, axis=2)             # s, 2
        tall = views[idx, 2][:, None] * TALL / d / (SENSOR * 9 / 16)           # the robots' height in picture heights
        ahead = (at[idx].mean(axis=1) - eye[:2])
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6)
        moving = speed[idx] > 0.4
        towards = (np.maximum(0, -(way[idx] * ahead[:, None]).sum(axis=2)) * moving).mean(axis=1)
        across = (np.abs(way[idx, :, 0] * ahead[:, None, 1] - way[idx, :, 1] * ahead[:, None, 0]) * moving).mean(axis=1)
        both = np.minimum(v, inside).min(axis=1)
        near = d.min(axis=1)
        frame = both ** 2 * (0.35 + np.clip(tall.min(axis=1) / 0.30, 0, 1.2)) * (1 + 0.25 * towards + 0.10 * across)
        frame *= np.clip((near - 1.7) / 1.2, 0, 1)                             # a robot does not run through the tripod, nor fill the picture
        frame += 0.05 * (eye[2] < 1.5)
        score[c], vis[c], size[c], azim[c] = frame, both, tall.min(axis=1), np.arctan2(-ahead[:, 0], -ahead[:, 1])
        pan = np.abs(np.diff(views[idx, 0])) * fps / STEP
        score[c, 1:] -= 0.30 * np.clip(pan - 0.9, 0, 2)                         # a whip pan
        wide_ok[c] = from_south[c] and eye[2] >= 2.5
    print(f"{m} cameras, {s} moments; the best camera of each moment sees {vis[score.argmax(axis=0), np.arange(s)].mean():.2f} of the robots")

    # ---- the cut
    lo, hi = max(2, round(args.shortest * fps / STEP)), round(args.longest * fps / STEP)
    total = np.concatenate([np.zeros((m, 1)), np.cumsum(score, axis=1)], axis=1)
    blind = np.concatenate([np.zeros((m, 1)), np.cumsum(vis < 0.5, axis=1)], axis=1)
    keep = 30
    best = {0: [(0.0, -1, None)]}                                              # end -> [(value, camera, back pointer)]
    for e in range(lo, s + 1):
        found = []
        for a in range(max(0, e - hi), e - lo + 1):
            if a not in best or (0 < s - e < lo):
                continue
            window = (total[:, e] - total[:, a]) / (e - a) * (e - a) - 1.5 * (blind[:, e] - blind[:, a])
            if a == 0:
                if e - a > round(args.opening * fps / STEP):
                    continue
                window = np.where(wide_ok[:, 0], window + 0.25 * (e - a), -1e9)   # seen from afar the robots are small: that is what this shot is for
            else:
                window = np.where(from_south, -1e9, window)
            if e == s:
                window = window + 0.5 * (e - a) * np.clip(size[:, -1] / 0.30, 0, 1.2) * vis[:, -1] / max(1, (e - a)) * 6   # the tag is seen large
            cams = np.argsort(-window)[:keep]
            for value, before, _ in best[a]:
                for c in cams:
                    if c == before or window[c] < -1e8:
                        continue
                    alike = 0.0
                    if before >= 0:
                        turn = abs((azim[c, min(a, s - 1)] - azim[before, min(a, s - 1)] + math.pi) % (2 * math.pi) - math.pi)
                        ratio = max(size[c, min(a, s - 1)], 1e-3) / max(size[before, min(a, s - 1)], 1e-3)
                        alike = 0.6 * (turn < math.radians(30) and 0.67 < ratio < 1.5)
                    found.append((value + window[c] - args.cut * (lo + hi) / 2 * (before >= 0) - alike * (lo + hi) / 2, int(c), (a, before)))
        if found:
            found.sort(key=lambda r: -r[0])
            seen, short = set(), []
            for r in found:
                if r[1] not in seen:
                    seen.add(r[1])
                    short.append(r)
                if len(short) >= keep:
                    break
            best[e] = short
    value, cam, back = best[s][0]
    cuts, e = [], s
    while cam >= 0:
        a, before = back
        cuts.append((a, e, cam))
        e, cam = a, before
        back = next((r[2] for r in best[e] if r[1] == cam), None) if cam >= 0 else None
    cuts.reverse()
    shots = []
    for a, e, c in cuts:
        k0, k1 = first + int(idx[a]), first + (int(idx[e]) if e < s else n)
        shots.append({"from": k0, "to": k1, "eye": [round(float(v), 3) for v in eyes[c]], "settle": args.settle, "least": args.least,
                      "sees": round(float(vis[c, a:e].mean()), 3), "tall": round(float(size[c, a:e].mean()), 3), "score": round(float(score[c, a:e].mean()), 3)})
        print(f"states {k0:4d} to {k1:4d} ({(k1 - k0) / fps:4.1f} s)  eye {shots[-1]['eye']}  sees {shots[-1]['sees']:.2f}  smaller robot {shots[-1]['tall']:.2f} of the height  score {shots[-1]['score']:.2f}")
    args.out.write_text(json.dumps({"scene": str(args.scene), "fps": fps, "shots": shots}, indent=1) + "\n")
    print(f"{len(shots)} shots, value {value:.1f}; written to {args.out}")
    if args.draw:
        draw(args.draw, scene, at_all, shots, hx, hy)


def draw(path, scene, at, shots, hx, hy):
    """The plan from above: every shot's stretch of the two paths in its colour, and where its camera stands."""
    from PIL import Image, ImageDraw
    span, px = max(hx, hy) + 5.6, 52
    side = int(2 * span * px)
    im = Image.new("RGB", (side, side), (12, 14, 22))
    q = ImageDraw.Draw(im)
    to = lambda x, y: (side / 2 + x * px, side / 2 - y * px)
    for p in scene["arena"]:
        if p["kind"] == "box" and p["role"] in ("part", "wall", "line"):
            t, h = np.array(p["turn"]).reshape(3, 3), p["size"]
            corners = [np.array(p["at"]) + t @ np.array([sx * h[0], sy * h[1], 0]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            q.polygon([to(c[0], c[1]) for c in corners], outline=(70, 76, 92) if p["role"] == "part" else (44, 48, 60))
    colours = [(255, 209, 102), (53, 176, 122), (242, 126, 203), (76, 141, 255), (255, 155, 84), (160, 110, 250), (29, 184, 206), (220, 220, 220), (255, 90, 77)]
    for j, shot in enumerate(shots):
        c = colours[j % len(colours)]
        for r in range(2):
            pts = [to(*at[i, r]) for i in range(shot["from"], shot["to"])]
            q.line(pts, fill=c, width=5 if r == 0 else 2)
        ex, ey = to(*shot["eye"][:2])
        q.ellipse([ex - 9, ey - 9, ex + 9, ey + 9], fill=c)
        mid = at[(shot["from"] + shot["to"]) // 2].mean(axis=0)
        q.line([ex, ey, *to(*mid)], fill=c, width=1)
        q.text((ex + 12, ey - 8), f"{j + 1}: {shot['from'] / 25:.1f}-{shot['to'] / 25:.1f} s, z {shot['eye'][2]}", fill=c)
    q.text((14, 12), "thick: chaser, thin: evader; dot: camera", fill=(200, 200, 200))
    im.save(path)
    print("drawn", path, im.size)


if __name__ == "__main__":
    main()
