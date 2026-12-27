#!/usr/bin/env python3
"""The eyes of the method: choose frames, enlarge them to read pixels, draw the fitted model into them.

    python arena/measure/look.py frames VIDEO OUT [--every 0.5] [--keep 60]     # the sharpest frame of every half second, the best 60 of these
    python arena/measure/look.py grid PICTURE U V OUT.png [--half 60]           # round the pixel (U, V), enlarged, a line every ten pixels
    python arena/measure/look.py draw READINGS.py NAME PICTURE OUT.png          # the fitted model over the picture that READINGS.py calls NAME

`frames` names a picture by its second in the video: t0269.8.jpg.  `draw` needs READINGS.fit.json, which views.py writes.  Yellow lines
are boards, green ones tubes and the edges between points that share two names; a circle is where the model says that something you have
read must be, a cross is where you read it, and the number is the miss in pixels.  A picture that the fit has not seen (one of CHECKS) gets its
camera from its own readings, with the arena held.

The pictures stay on your disk: frames of somebody's video do not go into the repository.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from views import Problem, load, project  # noqa: E402

YELLOW, GREEN, PINK, WHITE = (255, 205, 60), (60, 226, 150), (255, 48, 110), (255, 255, 255)


def frames(video, out, every, keep, rate=10, wide=960):
    """Sharp is what has strong small-scale contrast: the variance of the picture's Laplacian, measured at the same size for all."""
    import imageio_ffmpeg
    ffmpeg, high = imageio_ffmpeg.get_ffmpeg_exe(), wide * 9 // 16 // 2 * 2
    pipe = subprocess.Popen([ffmpeg, "-v", "error", "-i", str(video), "-vf", f"fps={rate},scale={wide}:{high}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    found, k = {}, 0
    while len(raw := pipe.stdout.read(wide * high)) == wide * high:
        grey = np.frombuffer(raw, np.uint8).reshape(high, wide).astype(np.float32)
        edges = 4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
        time, window = k / rate, int(k / rate / every)
        found[window] = max(found.get(window, (-1.0, 0.0)), (float(edges.var()), time))
        k += 1
    if pipe.wait() or not found:
        raise SystemExit(f"{video}: ffmpeg could not read it")
    out.mkdir(parents=True, exist_ok=True)
    for sharp, time in sorted(found.values(), reverse=True)[:keep]:
        subprocess.run([ffmpeg, "-v", "error", "-y", "-ss", f"{time:.2f}", "-i", str(video), "-frames:v", "1", "-q:v", "1", str(out / f"t{time:06.1f}.jpg")], check=True)
        print(f"t{time:06.1f}.jpg  sharpness {sharp:.0f}")


def words(size):
    try:
        return ImageFont.load_default(size)
    except TypeError:                                        # an older Pillow
        return ImageFont.load_default()


def grid(picture, u, v, out, half, side=900):
    """The pixel (u, v) of the picture stands in the middle; read off the lines, they are the picture's own pixels."""
    whole, scale = Image.open(picture).convert("RGB"), side / (2 * half)
    part = whole.crop((int(u - half), int(v - half), int(u + half), int(v + half))).resize((side, side), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(part, "RGBA")
    for axis, middle in enumerate((int(u), int(v))):
        for pixel in range((middle - half) // 10 * 10, middle + half + 1, 10):
            at = (pixel - middle + half) * scale
            if 0 <= at < side:
                strong = pixel % 50 == 0
                draw.line([(at, 0), (at, side)] if axis == 0 else [(0, at), (side, at)], fill=(255, 255, 255, 150 if strong else 60))
                if pixel % 20 == 0:
                    draw.text((at + 3, 3) if axis == 0 else (3, at + 2), str(pixel), fill=WHITE, font=words(15), stroke_width=2, stroke_fill=(0, 0, 0))
    c = side / 2
    draw.line([(c - 16, c), (c + 16, c)], fill=PINK, width=2)
    draw.line([(c, c - 16), (c, c + 16)], fill=PINK, width=2)
    part.save(out)


class Fitted:
    """The numbers of a fit, for one picture of it."""

    def __init__(self, path, name):
        data, fit = load(path), json.loads(Path(path).with_suffix(".fit.json").read_text())
        self.known, self.boards, self.tubes = {"0": 0.0, **fit["fixed"], **fit["values"]}, getattr(data, "BOARDS", None) or {}, getattr(data, "TUBES", None) or {}
        self.rings = getattr(data, "RINGS", None) or {}
        self.arena = Problem({}, {}, [], {n: v for n, v in self.known.items() if n != "0"}, {}, boards=self.boards, tubes=self.tubes, rings=self.rings)      # says where a reading lies
        self.all = [*data.READINGS, *getattr(data, "LOOSE", []), *getattr(data, "CHECKS", [])]
        self.mine = [r for r in self.all if r[0] == name]
        if name not in data.CAMERAS or not self.mine:
            raise SystemExit(f"{path} has no readings in a picture {name}; it has: {' '.join(sorted({r[0] for r in self.all}))}")
        self.size = data.SIZE[name]
        if all(n in self.known for n in data.CAMERAS[name]):
            self.camera = [self.known[n] for n in data.CAMERAS[name]]
        else:                                                # the fit has not seen this picture: find its camera alone
            alone = Problem(data.SIZE, {name: data.CAMERAS[name]}, self.mine, {n: v for n, v in self.known.items() if n != "0"}, data.START, getattr(data, "PIXEL", 2.0),
                            boards=self.boards, roll=getattr(data, "ROLL", None), tubes=self.tubes, rings=self.rings, fine=getattr(data, "FINE", None), grain=getattr(data, "GRAIN", 0.0),
                            last=getattr(data, "LAST_STAGE", False))
            state = alone.fit()[0]
            self.camera = [alone.value(state, n) for n in data.CAMERAS[name]]

    def value(self, name):
        from views import offset
        base, shift = (name, 0.0) if name in self.known else offset(name)
        return self.known[base] + shift

    def corner(self, board, a, b, height):
        x, y, turn, long, wide = (self.value(n) for n in self.boards[board])
        a, b, c, d = a * long / 2, b * wide / 2, np.cos(turn), np.sin(turn)
        return (x + a * c - b * d, y + a * d + b * c, height)

    def place(self, r):
        """The point a reading is of, or None where it lies somewhere along an edge."""
        return None if "?" in r[2:4] else tuple(self.arena.place(None, r))

    def round(self, ring, t):
        x, y, z, turn, radius = (self.value(n) for n in self.rings[ring])
        return (x + radius * np.cos(2 * np.pi * t) * np.cos(turn), y + radius * np.cos(2 * np.pi * t) * np.sin(turn), z + radius * np.sin(2 * np.pi * t))

    def edges(self):
        """(kind, point, point) of everything the numbers describe."""
        for board in self.boards:                            # the height at a corner is what the readings there call it; one name for all of a level board
            read = {r[2:5] for r in self.all if len(r) == 7 and r[1] == board and not any(isinstance(n, str) for n in r[2:4]) and "~" not in r[4] and self.value(r[4]) > 0.06}
            square = {q for q in read if abs(q[0]) == abs(q[1]) == 1}
            names = {z for *_, z in square} or {r[4] for r in self.all if len(r) == 7 and r[1] == board and "~" not in r[4] and self.value(r[4]) > 0.06}
            if not names:                                    # only its feet were read
                continue
            if not square and len(read) > 2:                 # corners that are not a board's (a six-sided box): round them by their angle
                for level in {z for *_, z in read}:
                    q = sorted({(a, b) for a, b, z in read if z == level}, key=lambda t: np.arctan2(t[1], t[0]))
                    yield from ((YELLOW, self.corner(board, *p, self.value(level)), self.corner(board, *o, self.value(level))) for p, o in zip(q, q[1:] + q[:1]))
                continue
            if len({q[:2] for q in square}) < len(square):   # a corner read at several heights: a level frame at each
                for level in names:
                    q = [self.corner(board, a, b, self.value(level)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    yield from ((YELLOW, p, o) for p, o in zip(q, q[1:] + q[:1]))
                continue
            heights = {q[:2]: q[2] for q in square}
            corners = [(a, b) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)) if (a, b) in heights or len(names) == 1]
            points = {q: self.corner(board, *q, self.value(heights.get(q, next(iter(names))))) for q in corners}
            for q, p in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), ((1, -1), (1, 1), (-1, 1), (-1, -1))):
                if q in points and p in points:
                    yield YELLOW, points[q], points[p]
        for ends in self.tubes.values():
            if all(n in self.known for n in ends):
                e = [self.value(n) for n in ends]
                yield GREEN, tuple(e[:3]), tuple(e[3:])
        for ring in self.rings:
            if all(n in self.known for n in self.rings[ring]):
                yield from ((GREEN, self.round(ring, k / 36), self.round(ring, (k + 1) / 36)) for k in range(36))
        named = sorted({r[1:4] for r in self.all if len(r) == 6})
        for i, p in enumerate(named):                        # points that share two of their three names lie on one edge of a thing
            for q in named[i + 1:]:
                if sum(a == b for a, b in zip(p, q)) == 2:
                    yield (GREEN if p[2] != q[2] else YELLOW), tuple(self.value(n) for n in p), tuple(self.value(n) for n in q)


def draw(path, name, picture, out):
    fit, image = Fitted(path, name), Image.open(picture).convert("RGB")
    scale, thick = image.width / fit.size[0], max(1, image.width // 900)
    pen, x, y, z, yaw, pitch = ImageDraw.Draw(image), *fit.camera[:5]
    ahead, eye = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)]), np.array([x, y, z])
    see = lambda points: project(fit.camera, np.asarray(points, dtype=float), (fit.size[0] / 2, fit.size[1] / 2)) * scale      # noqa: E731
    for colour, a, b in fit.edges():
        line = np.linspace(a, b, 13)                         # a lens that bends makes a curve of it
        front, seen = (line - eye) @ ahead > 0.3, see(line)
        for k in range(len(line) - 1):                       # a wide lens sees part of a line that begins beside the camera
            if front[k] and front[k + 1] and np.abs(seen[k:k + 2]).max() < 4 * image.width:
                pen.line([tuple(seen[k]), tuple(seen[k + 1])], fill=colour, width=thick)
    misses, r0, font = [], 5 * thick, words(max(12, image.width // 110))
    for r in fit.mine:
        point = fit.place(r)
        u, v = r[-2] * scale, r[-1] * scale
        pen.line([(u - r0, v), (u + r0, v)], fill=PINK, width=thick)
        pen.line([(u, v - r0), (u, v + r0)], fill=PINK, width=thick)
        if point is not None:
            pu, pv = see([point])[0]
            miss = float(np.hypot(pu - u, pv - v)) / scale
            misses.append((miss, r[1:-2]))
            pen.ellipse([pu - r0, pv - r0, pu + r0, pv + r0], outline=WHITE, width=thick)
            pen.text((u + 1.5 * r0, v - 3 * r0), f"{miss:.0f}", fill=WHITE, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    image.save(out)
    misses.sort(key=lambda m: -m[0])
    print(f"{name}: {len(misses)} points, median miss {np.median([m for m, _ in misses]):.1f} px; farthest: " + "; ".join(f"{','.join(map(str, what))} {m:.0f} px" for m, what in misses[:6]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="what", required=True)
    f = s.add_parser("frames"); f.add_argument("video", type=Path); f.add_argument("out", type=Path); f.add_argument("--every", type=float, default=0.5); f.add_argument("--keep", type=int, default=60)
    g = s.add_parser("grid"); g.add_argument("picture", type=Path); g.add_argument("u", type=float); g.add_argument("v", type=float); g.add_argument("out", type=Path); g.add_argument("--half", type=int, default=60)
    d = s.add_parser("draw"); d.add_argument("readings", type=Path); d.add_argument("name"); d.add_argument("picture", type=Path); d.add_argument("out", type=Path)
    a = p.parse_args()
    if a.what == "frames":
        frames(a.video, a.out, a.every, a.keep)
    elif a.what == "grid":
        grid(a.picture, a.u, a.v, a.out, a.half)
    else:
        draw(a.readings, a.name, a.picture, a.out)


if __name__ == "__main__":
    main()
