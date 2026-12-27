#!/usr/bin/env python3
"""The program that proposes readings: where the edges of a fitted arena's boards and the middle lines of its tubes lie in a picture.

    python find.py READINGS.py PICTURE.png NAME [--reach 8] [--sheet OUT.jpg]      # NAME as in READINGS.py; needs READINGS.fit.json; needs numpy and OpenCV

It takes the fit so far, looks within --reach pixels of the place where the fit foretells a thing, and prints rows as BY_PROGRAM holds them.  It finds nothing by
itself: the first cameras come from corners read by eye.  With --sheet every tube it found is enlarged with its mark on it.  LOOK AT EVERY ONE: of 153 tubes found in the
low pictures of wct2026, 43 lay on another dark band, and one rail had been carried 8 cm too high by them.

A board's corner is the place where two of its edges meet, each a straight line through the strongest changes of colour along it (400 random pairs of points, the line most
points agree with), so a corner that a rounded edge or a fitting hides is found all the same; it counts if the edges are seen to within 28 pixels of it.  A tube is a dark band of
the width that the fit foretells, its middle that between its two edges at half height; it counts if it is seen on a quarter of its length.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from views import load, offset, project

CORNERS = {"sw": (-1, -1), "se": (1, -1), "ne": (1, 1), "nw": (-1, 1)}


class Picture:
    def __init__(self, path, camera, size):
        self.colour = cv2.GaussianBlur(cv2.imread(str(path)), (0, 0), 0.8)
        self.grey = cv2.GaussianBlur(cv2.imread(str(path)), (0, 0), 0.6).astype(np.float32).mean(2)
        self.camera, (self.w, self.h) = np.array(camera, float), size
        yaw, pitch = camera[3:5]
        self.ahead = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])

    def see(self, points):
        return project(self.camera, np.atleast_2d(np.asarray(points, float)), (self.w / 2, self.h / 2))

    def depth(self, points):
        return (np.atleast_2d(points) - self.camera[:3]) @ self.ahead

    def inside(self, p, rim=6):
        return (p[:, 0] > rim) & (p[:, 0] < self.w - rim - 1) & (p[:, 1] > rim) & (p[:, 1] < self.h - rim - 1)

    @staticmethod
    def at(image, places):
        m = np.asarray(places, np.float32).reshape(-1, 1, 2)
        out = np.concatenate([cv2.remap(image, m[i:i + 30000, :, 0], m[i:i + 30000, :, 1], cv2.INTER_LINEAR) for i in range(0, len(m), 30000)])
        return out.reshape(*np.shape(places)[:-1], -1).astype(np.float32)


def agreed(x, y, tolerance, steepest, rng, count, rounds=500):
    """The straight line y = a (1 - x) + b x that most points lie on: (a, b, which points)."""
    best = (None, -9.0)
    for _ in range(rounds):
        i, j = rng.integers(len(x), size=2)
        if abs(x[i] - x[j]) < 0.15:
            continue
        slope = (y[j] - y[i]) / (x[j] - x[i])
        start = y[i] - slope * x[i]
        if abs(slope) > steepest:
            continue
        ok = np.abs(y - slope * x - start) < tolerance
        score = len(np.unique(x[ok])) / count - 0.01 * abs(start + slope / 2)      # all else equal, the one nearer to the foretold place
        if score > best[1]:
            best = (ok, score)
    ok = best[0]
    for _ in range(3):
        if ok is None or ok.sum() < 5:
            return None
        line = np.linalg.lstsq(np.stack([1 - x[ok], x[ok]], 1), y[ok], rcond=None)[0]
        ok = np.abs(y - (1 - x) * line[0] - x * line[1]) < tolerance
    return (*line, ok) if ok.sum() >= 5 else None


def edge(picture, a, b, middle, reach):
    """A board's edge from a to b: how far outwards it is seen from its foretold place at both ends, and the first and last place where it is seen."""
    t = np.linspace(0, 1, 400)
    line = a + t[:, None] * (b - a)
    if (picture.depth(line) < 0.3).any():
        return None
    p = picture.see(line)
    long = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    if long < 8:
        return None
    n = int(np.clip(long / 1.5, 8, 220))
    ts = np.linspace(max(0.04, 3 / long), 1 - max(0.04, 3 / long), n)
    on = lambda s: np.stack([np.interp(np.clip(s, 0, 1), t, p[:, k]) for k in (0, 1)], 1)      # noqa: E731
    c, d = on(ts), on(ts + 0.01) - on(ts - 0.01)
    d /= np.linalg.norm(d, axis=1)[:, None]
    normal = np.stack([d[:, 1], -d[:, 0]], 1)
    if ((picture.see(middle)[0] - c) * normal).sum(1).mean() > 0:
        normal = -normal                                     # outwards
    seen = picture.inside(c)
    if seen.sum() < max(6, 0.15 * n):
        return None
    s = np.arange(-reach - 4, reach + 2.01, 0.5)
    profile = picture.at(picture.colour, c[:, None] + s[None, :, None] * normal[:, None])
    change, places = np.linalg.norm(profile[:, 4:] - profile[:, :-4], axis=2), s[2:-2]
    found = []
    for i in np.nonzero(seen)[0]:
        g = change[i]
        near = np.nonzero(np.abs(places) <= reach)[0][1:-1]
        for k in near:
            if g[k] >= g[k - 1] and g[k] > g[k + 1] and g[k] > max(14, 0.35 * g[near].max()):
                bow = g[k - 1] - 2 * g[k] + g[k + 1]
                found.append((ts[i], places[k] + (0.25 * (g[k - 1] - g[k + 1]) / bow if bow else 0)))
    if len(found) < 5:
        return None
    x, y = np.array(found).T
    line = agreed(x, y, 0.9, 1.2 * reach, np.random.default_rng(0), n)
    return None if line is None else (line[0], line[1], x[line[2]].min() * long, (1 - x[line[2]].max()) * long)


def corners(picture, points, reach, gap=28):
    """{corner: pixel} of a board given by its corners in the order sw, se, ne, nw."""
    middle, out = points.mean(0), {}
    edges = [edge(picture, points[i], points[(i + 1) % 4], middle, reach) for i in range(4)]

    def normal(a, b, where):
        p, q = picture.see(a + (b - a) * where)[0], picture.see(a + (b - a) * (where + 0.02))[0]
        d = (q - p) / np.linalg.norm(q - p)
        m = np.array([d[1], -d[0]])
        return -m if (picture.see(middle)[0] - p) @ m > 0 else m

    for i, name in enumerate(CORNERS):
        before, after = edges[i - 1], edges[i]
        if before is None or after is None or max(before[3], after[2]) > gap:
            continue
        both = np.array([normal(points[i - 1], points[i], 0.96), normal(points[i], points[(i + 1) % 4], 0.02)])
        if abs(np.linalg.det(both)) > 0.15:
            out[name] = picture.see(points[i])[0] + np.linalg.solve(both, [before[1], after[0]])
    return out


def tube(picture, a, b, reach, radius=0.0242):
    """Three places on the middle line of a tube from a to b, or None."""
    t = np.linspace(0, 1, 300)
    line = a + t[:, None] * (b - a)
    front = picture.depth(line) > 0.35
    seen = np.nonzero(front)[0]
    seen = seen[picture.inside(picture.see(line[seen]), 5)] if len(seen) else seen
    if len(seen) < 20:
        return None
    long = np.linalg.norm(np.diff(picture.see(line[seen]), axis=0), axis=1).sum()
    if long < 14:
        return None
    n = int(np.clip(long / 2, 10, 160))
    ts = np.linspace(t[seen[0]] + 0.02, t[seen[-1]] - 0.02, n)
    points = a + ts[:, None] * (b - a)
    c, d = picture.see(points), picture.see(points + 0.004 * (b - a)) - picture.see(points - 0.004 * (b - a))
    d /= np.linalg.norm(d, axis=1)[:, None]
    normal, width = np.stack([-d[:, 1], d[:, 0]], 1), 2 * radius * picture.camera[6] / picture.depth(points)
    if np.median(width) < 2.5:
        return None
    found = []
    for k in range(n):
        half, step = width[k] / 2, max(0.25, width[k] / 24)
        s = np.arange(-reach - 1.1 * width[k] - 3, reach + 1.1 * width[k] + 3, step)
        g = picture.at(picture.grey[:, :, None], c[k] + s[:, None] * normal[k])[:, 0]
        total = np.concatenate([[0], np.cumsum(g)])
        index = lambda v: np.clip(np.rint((v - s[0]) / step).astype(int), 0, len(s))      # noqa: E731
        mean = lambda p, q: (total[index(q)] - total[index(p)]) / np.maximum(index(q) - index(p), 1)      # noqa: E731
        m, rim, side = s[np.abs(s) <= reach], max(0.8, 0.12 * width[k]), max(2.0, 0.35 * width[k])
        dark = mean(m - 0.8 * half, m + 0.8 * half)
        jump = np.minimum(mean(m - half - rim - side, m - half - rim), mean(m + half + rim, m + half + rim + side)) - dark
        for j in range(1, len(m) - 1):
            if not (jump[j] > 22 and jump[j] >= jump[j - 1] and jump[j] > jump[j + 1]):
                continue
            edges = []
            for sign in (-1, 1):                             # each edge at half the way from the tube's grey to the grey beside it
                near, far = m[j] + sign * (half + rim), m[j] + sign * (half + rim + side)
                level = (float(mean(np.array(min(near, far)), np.array(max(near, far)))) + dark[j]) / 2
                z = np.arange(0.2 * half, 1.9 * half + rim, step)
                v = np.interp(m[j] + sign * z, s, g)
                up = np.nonzero((v[:-1] <= level) & (v[1:] > level))[0]
                if len(up):
                    edges.append(m[j] + sign * (z[up[0]] + (level - v[up[0]]) / (v[up[0] + 1] - v[up[0]]) * step))
            if len(edges) == 2 and 0.55 < (edges[1] - edges[0]) / width[k] < 1.6:
                found.append((ts[k], sum(edges) / 2))
    if len(found) < 6:
        return None
    x, y = np.array(found).T
    u = (x - ts[0]) / (ts[-1] - ts[0])
    line = agreed(u, y, 0.7 + 0.07 * float(np.median(width)), 1.6 * reach, np.random.default_rng(1), n)
    if line is None or len(np.unique(u[line[2]])) < 0.25 * n:
        return None
    out = []
    for q in np.quantile(u[line[2]], [0.08, 0.5, 0.92]):
        place = a + (ts[0] + q * (ts[-1] - ts[0])) * (b - a)
        d = picture.see(place + 0.004 * (b - a))[0] - picture.see(place - 0.004 * (b - a))[0]
        d /= np.linalg.norm(d)
        out.append(picture.see(place)[0] + ((1 - q) * line[0] + q * line[1]) * np.array([-d[1], d[0]]))
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("readings", type=Path); p.add_argument("picture", type=Path); p.add_argument("name"); p.add_argument("--reach", type=float, default=8); p.add_argument("--sheet", type=Path)
    a = p.parse_args()
    data, fit = load(a.readings), json.loads(a.readings.with_suffix(".fit.json").read_text())
    known = {"0": 0.0, **fit["fixed"], **fit["values"]}
    value = lambda n: known[n] if n in known else known[offset(n)[0]] + offset(n)[1]      # noqa: E731
    picture = Picture(a.picture, [value(n) for n in data.CAMERAS[a.name]], data.SIZE[a.name])
    print(f'    "{a.name}": """')
    for board, names in data.BOARDS.items():
        if any(n not in known for n in names) or not data.GUESS[board][5]:
            continue
        x, y, turn, long, wide = (value(n) for n in names)
        points = []
        for corner in CORNERS:
            u, v = data.place(board, corner)
            points.append((x + u * long / 2 * np.cos(turn) - v * wide / 2 * np.sin(turn), y + u * long / 2 * np.sin(turn) + v * wide / 2 * np.cos(turn), value(data.height(board, corner))))
        points = np.array(points)
        found = corners(picture, points, a.reach) if (picture.depth(points) > 0.3).all() else {}
        if found:
            print(f"        corners: {board} " + " ".join(f"{c} {u:.2f} {v:.2f}" for c, (u, v) in found.items()))
    tiles = []
    for name, six in data.TUBES.items():
        if any(n not in known for n in six):
            continue
        v = np.array([value(n) for n in six])
        found = tube(picture, v[:3], v[3:], a.reach)
        if found is None:
            continue
        print(f"        tubes: {name} " + " ".join(f"{u:.2f} {w:.2f}" for u, w in found))
        if a.sheet:
            x0, y0 = np.rint(found[1]).astype(int) - 24
            big = cv2.copyMakeBorder(cv2.imread(str(a.picture)), 48, 48, 48, 48, cv2.BORDER_CONSTANT)[y0 + 48:y0 + 96, x0 + 48:x0 + 96]
            big = cv2.resize(cv2.normalize(big, None, 10, 245, cv2.NORM_MINMAX), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            for k in np.linspace(0, 1, 40):
                q = ((found[0] + k * (found[2] - found[0]) - (x0, y0) + 0.5) * 4).astype(int)
                if (q > 0).all() and (q < 192).all():
                    cv2.circle(big, tuple(int(c) for c in q), 1, (255, 0, 255), -1)
            cv2.putText(big, name, (3, 187), 0, 0.42, (0, 255, 255), 1)
            tiles.append(big)
    print('        """,')
    if a.sheet and tiles:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
        cv2.imwrite(str(a.sheet), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))


if __name__ == "__main__":
    main()
