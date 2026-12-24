#!/usr/bin/env python3
"""Broadcast graphics for the frames of venue.py, and the film.

    python render/overlay.py --scene scene/ --frames frames/ --film replay.mp4
    python render/overlay.py --scene scene/ --frames still/ --still 237 --out still.png [--small still.jpg]
    python render/overlay.py --scene scene/ --frames frames/ --film replay.mp4 --preview preview.webp

Every number on the picture is read from scene.json: the time, the gap between the two robots, their speeds over the last
0.4 s, the players' names and the result.  The film runs at the recording's own rate, one frame per recorded state, and
holds its last picture for HOLD seconds.  Needs numpy, Pillow and, for the film, imageio-ffmpeg.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TITLE, SUBTITLE = "RobotWCT", "Two humanoid robots, each steered by a language model"
NOTE = "Rendered replay of a recorded simulation"
NAMES = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "gpt": "GPT-6 Astra", "rules": "Fixed rules",
         "qwen4": "Qwen4-35B-A3B", "qwen38": "Qwen3.8-27B"}
INK = {"chaser": (232, 58, 48), "evader": (56, 132, 255)}
WHITE, SOFT, DARK = (255, 255, 255), (186, 196, 212), (10, 14, 22)
HOLD = 2.6
FONTS = {"black": ("Lato-Black.ttf", "Lato-Heavy.ttf"), "bold": ("Lato-Bold.ttf", "Lato-Semibold.ttf"), "text": ("Lato-Medium.ttf", "Lato-Regular.ttf")}
PLACES = ("/usr/share/fonts/truetype/lato", "/usr/local/share/fonts", "/Library/Fonts")
SMOOTH = 3                              # shapes are drawn this much larger and reduced, for clean edges

_fonts = None


@lru_cache(maxsize=None)
def font(kind, size):
    for folder in ([_fonts] if _fonts else []) + list(PLACES):
        for name in FONTS[kind]:
            if (Path(folder) / name).is_file():
                return ImageFont.truetype(str(Path(folder) / name), size)
    return ImageFont.load_default(size)


class Pen:
    """Shapes and text on a transparent layer, in units of a 1080-line picture; `scale` makes every unit that much
    larger, for a film that will be watched small.  The layer is `wide` by `tall` units."""

    def __init__(self, size, scale=1.0):
        self.size, self.unit = size, size[1] / 1080 * scale
        self.wide, self.tall = size[0] / self.unit, size[1] / self.unit
        self.big = Image.new("RGBA", (size[0] * SMOOTH, size[1] * SMOOTH), (0, 0, 0, 0))
        self.shapes, self.words = ImageDraw.Draw(self.big), []

    def panel(self, x0, y0, x1, y1, fill, radius=0, corners=None):
        k = self.unit * SMOOTH
        self.shapes.rounded_rectangle([x0 * k, y0 * k, x1 * k, y1 * k], radius=radius * k, fill=fill, corners=corners)

    def polygon(self, points, fill):
        k = self.unit * SMOOTH
        self.shapes.polygon([(x * k, y * k) for x, y in points], fill=fill)

    def ring(self, x, y, r, width, fill):
        k = self.unit * SMOOTH
        self.shapes.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], outline=fill, width=max(1, round(width * k)))

    def text(self, x, y, words, kind, size, fill, anchor="ls", spacing=0.0):
        """Baseline text; anchor's first letter: l, m or r.  spacing: extra space between letters."""
        f = font(kind, round(size * self.unit))
        if spacing:
            widths = [f.getlength(c) / self.unit + spacing for c in words]
            x -= {"l": 0.0, "m": 0.5, "r": 1.0}[anchor[0]] * (sum(widths) - spacing)
            for c, w in zip(words, widths):
                self.words.append((x, y, c, f, fill, "ls"))
                x += w
        else:
            self.words.append((x, y, words, f, fill, anchor))

    def digits(self, x, y, words, kind, size, fill, anchor="ls"):
        """Digits in cells of equal width, so that a running number does not tremble."""
        f = font(kind, round(size * self.unit))
        cell = max(f.getlength(c) for c in "0123456789") / self.unit
        widths = [cell if c.isdigit() else f.getlength(c) / self.unit for c in words]
        x -= {"l": 0.0, "m": 0.5, "r": 1.0}[anchor[0]] * sum(widths)
        for c, w in zip(words, widths):
            self.words.append((x + w / 2, y, c, f, fill, "ms"))
            x += w

    def width(self, words, kind, size):
        return font(kind, round(size * self.unit)).getlength(words) / self.unit

    def onto(self, image):
        layer = self.big.resize(self.size, Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(layer)
        for x, y, words, f, fill, anchor in self.words:
            draw.text((x * self.unit, y * self.unit), words, font=f, fill=fill, anchor=anchor)
        return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def project(camera, k, pen, point):
    """Where on the pen's layer, in its units, the camera of frame k sees a point; None if behind it."""
    azimuth, elevation, focal = camera["views"][k]
    forward = np.array([math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation), math.sin(elevation)])
    right = np.array([math.cos(azimuth), -math.sin(azimuth), 0.0])
    d = np.asarray(point, float) - np.asarray(camera["eyes"][k] if "eyes" in camera else camera["eye"], float)
    depth = float(d @ forward)
    if depth <= 0.1:
        return None
    scale = focal / camera["sensor"] * pen.wide
    return pen.wide / 2 + scale * float(d @ right) / depth, pen.tall / 2 - scale * float(d @ np.cross(right, forward)) / depth


def lens(image, glow=0.30, dark=0.16):
    """What a lens adds: a faint glow round bright things and slightly darker corners."""
    a = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    bright = a * np.clip((a.max(axis=2, keepdims=True) - 0.78) / 0.22, 0.0, 1.0)
    small = Image.fromarray((255 * bright).astype(np.uint8)).resize((w // 4, h // 4), Image.Resampling.BOX)
    halo = sum(np.asarray(small.filter(ImageFilter.GaussianBlur(r * h / 4)).resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0 * s
               for r, s in ((0.008, 0.6), (0.035, 0.4)))
    a = 1.0 - (1.0 - a) * (1.0 - glow * halo)
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    a *= (1.0 - dark * np.clip((x * x + y * y) / 2.0, 0.0, 1.0) ** 1.5)[..., None]
    return Image.fromarray((255 * a.clip(0.0, 1.0) + 0.5).astype(np.uint8))


def name_tags(pen, scene, camera, k, heads):
    tags = []
    for i, robot in enumerate(("chaser", "evader")):
        near = [heads[j][i] for j in range(max(0, k - 4), min(len(heads), k + 5))]
        spot = project(camera, k, pen, np.mean(near, axis=0))
        if spot:
            words = NAMES.get(scene["players"][robot], scene["players"][robot])
            tags.append({"robot": robot, "words": words, "x": spot[0], "tip": spot[0], "y": spot[1] - 16, "half": pen.width(words, "bold", 23) / 2 + 15})
    if len(tags) == 2:                                    # close together: move them apart, each stays over its robot
        a, b = sorted(tags, key=lambda t: t["x"])
        over = a["half"] + b["half"] + 10 - (b["x"] - a["x"])
        if over > 0 and abs(a["y"] - b["y"]) < 48:
            a["x"], b["x"] = a["x"] - over / 2, b["x"] + over / 2
    for t in tags:
        x, y, ink = t["x"], t["y"], INK[t["robot"]]
        pen.panel(x - t["half"], y - 46, x + t["half"], y - 11, (*ink, 238), 7)
        tip = min(max(t["tip"], x - t["half"] + 14), x + t["half"] - 14)
        pen.polygon([(tip - 9, y - 12), (tip + 9, y - 12), (t["tip"], y)], (*ink, 238))
        pen.text(x, y - 20.5, t["words"], "bold", 23, WHITE, "ms")


def score_bar(pen, scene, k, wide):
    row, y0, y1 = scene["screen"][k], pen.tall - 136, pen.tall - 44
    longest = max(pen.width(NAMES.get(p, p), "black", 35) for p in scene["players"].values())
    middle, half = wide / 2, min(max(560, longest + 330), wide / 2 - 24)      # wider for a long name: it must end before the speed
    pen.panel(middle - half, y0, middle + half, y1, (*DARK, 226), 12)
    pen.panel(middle - half, y0, middle - half + 10, y1, (*INK["chaser"], 255), 12, (True, False, False, True))
    pen.panel(middle + half - 10, y0, middle + half, y1, (*INK["evader"], 255), 12, (False, True, True, False))
    pen.panel(middle - 142, y0, middle + 142, y1, (28, 36, 52, 240))
    for side, robot, i in ((-1, "chaser", 0), (1, "evader", 1)):
        ink = tuple(min(255, int(c * 0.72 + 80)) for c in INK[robot])
        outer, inner, near, far = middle + side * (half - 34), middle + side * 168, "ls" if side < 0 else "rs", "rs" if side < 0 else "ls"
        pen.text(outer, y0 + 34, robot.upper(), "bold", 19, ink, near, 2.2)
        pen.text(outer, y0 + 73, NAMES.get(scene["players"][robot], scene["players"][robot]), "black", 35, WHITE, near)
        speed = f"{row['speed'][i]:.1f}"
        unit = pen.width(" m/s", "text", 21)
        x = inner - unit if side < 0 else inner + pen.width("0.0", "bold", 32) + 2
        pen.digits(x, y0 + 71, speed, "bold", 32, WHITE, "rs")
        pen.text(x, y0 + 71, " m/s", "text", 21, SOFT, "ls")
        pen.text(inner, y0 + 34, "SPEED", "bold", 15, SOFT, far, 1.8)
    clock, unit = f"{row['t']:.2f}", pen.width(" s", "bold", 26)
    pen.digits(middle - unit / 2, y0 + 48, clock, "black", 46, WHITE, "ms")
    cell = max(pen.width(c, "black", 46) for c in "0123456789")
    pen.text(middle - unit / 2 + (cell * sum(c.isdigit() for c in clock) + pen.width(".", "black", 46)) / 2, y0 + 48, " s", "bold", 26, SOFT, "ls")
    pen.digits(middle, y0 + 79, f"GAP {row['gap']:.2f} m", "bold", 22, SOFT, "ms")


def corner_texts(pen, wide, legend=True):
    """The title, top left; what the rings and ribbons are, top right; the note, bottom right.  Without `legend`: the
    title alone, for a film whose page says the rest."""
    pen.text(wide - 44, pen.tall - 20, NOTE, "text", 17, (236, 240, 246, 215), "rs")
    pen.panel(44, 44, 50, 118 if legend else 100, (*INK["chaser"], 255))
    pen.panel(50, 44, 56, 118 if legend else 100, (*INK["evader"], 255))
    if not legend:
        pen.panel(56, 44, 56 + pen.width(TITLE, "black", 42) + 40, 100, (*DARK, 205), 10, (False, True, True, False))
        pen.text(76, 87, TITLE, "black", 42, WHITE)
        return
    w = max(pen.width(TITLE, "black", 42), pen.width(SUBTITLE, "text", 20)) + 40
    pen.panel(56, 44, 56 + w, 118, (*DARK, 205), 10, (False, True, True, False))
    pen.text(76, 84, TITLE, "black", 42, WHITE)
    pen.text(77, 107, SUBTITLE, "text", 20, SOFT)
    a, b = "point the model named", "path of the last 2 s"
    w = pen.width(a, "text", 19) + pen.width(b, "text", 19) + 156
    x = wide - 44 - w
    pen.panel(x, 44, wide - 44, 84, (*DARK, 190), 10)
    for dx, robot in ((26, "chaser"), (50, "evader")):
        pen.ring(x + dx, 64, 8.5, 3.0, (*INK[robot], 255))
    pen.text(x + 68, 70.5, a, "text", 19, WHITE)
    x += 68 + pen.width(a, "text", 19) + 24
    pen.panel(x, 59, x + 38, 63, (*INK["chaser"], 255), 2)
    pen.panel(x, 66, x + 38, 70, (*INK["evader"], 255), 2)
    pen.text(x + 48, 70.5, b, "text", 19, WHITE)


def result_card(pen, scene, wide, share):
    """The result, sliding in while the last picture is held."""
    if scene["outcome"] not in ("tag", "evaded"):
        return
    who = {r: NAMES.get(p, p) for r, p in scene["players"].items()}
    winner = "chaser" if scene["outcome"] == "tag" else "evader"
    head = "TAG" if winner == "chaser" else "ESCAPED"
    line = f"{who['chaser']} catches {who['evader']} after {scene['seconds']:.2f} s" if winner == "chaser" else \
        f"{who['evader']} stays free for {scene['seconds']:g} s"
    ease, middle = 1 - (1 - share) ** 3, wide / 2
    alpha, half = int(238 * ease), pen.width(line, "bold", 34) / 2 + 130
    y = 170 - 26 * (1 - ease)
    w = pen.width(head, "black", 58) + 56
    pen.panel(middle - half, y, middle + half, y + 92, (*DARK, alpha), 12)
    pen.panel(middle - half, y, middle - half + w, y + 92, (*INK[winner], alpha), 12, (True, False, False, True))
    pen.text(middle - half + w / 2, y + 66, head, "black", 58, (*WHITE, int(255 * ease)), "ms")
    pen.text(middle + w / 2, y + 58, line, "bold", 34, (*WHITE, int(255 * ease)), "ms")


def caption(pen, scene, k, wide):
    """A slim line for a still: the moment and who plays, no score bar."""
    row, who = scene["screen"][k], {r: NAMES.get(p, p) for r, p in scene["players"].items()}
    words = f"{row['t']:.2f} s   ·   gap {row['gap']:.2f} m"
    w = pen.width(TITLE, "black", 30) + pen.width(words, "text", 22) + pen.width(who["chaser"], "bold", 22) \
        + pen.width(who["evader"], "bold", 22) + pen.width(" chases ", "text", 22) + 140
    x, y = 44, pen.tall - 102
    pen.panel(x, y, x + w, y + 58, (*DARK, 205), 10)
    pen.panel(x, y, x + 6, y + 58, (*INK["chaser"], 255), 3)
    pen.text(x + 24, y + 40, TITLE, "black", 30, WHITE)
    x += 24 + pen.width(TITLE, "black", 30) + 34
    for words_, kind, ink in ((who["chaser"], "bold", INK["chaser"]), (" chases ", "text", SOFT), (who["evader"], "bold", INK["evader"]),
                              ("     " + words, "text", SOFT)):
        pen.text(x, y + 38, words_, kind, 22, (*ink, 255))
        x += pen.width(words_, kind, 22)
    pen.text(wide - 44, pen.tall - 20, NOTE, "text", 17, (236, 240, 246, 215), "rs")


def picture(image, k, scene, camera, heads, held=0.0, clean=False, minimal=False, scale=1.0, legend=True):
    image = lens(image)
    if clean:
        return image
    pen = Pen(image.size, scale)
    wide = pen.wide
    if minimal:
        caption(pen, scene, k, wide)
        return pen.onto(image)
    if held <= 0:                                         # the result card names both and stands where the tags would be
        name_tags(pen, scene, camera, k, heads)
    score_bar(pen, scene, k, wide)
    corner_texts(pen, wide, legend)
    if held > 0:
        result_card(pen, scene, wide, min(1.0, held / 0.45))
    return pen.onto(image)


def head_points(folder):
    """A point above each robot's head for every state."""
    recorded = np.load(folder / "poses.npz")
    links = [str(n) for n in recorded["links"]]
    torso = recorded["poses"][:, :, links.index("torso_link"), :3]
    return (torso + np.array([0.0, 0.0, 0.62])).tolist()


def _frame(job):
    global _fonts
    folder, frames, k, held, fonts, clean, scale, legend = job
    _fonts = fonts
    scene, camera = json.loads((folder / "scene.json").read_text()), json.loads((frames / "camera.json").read_text())
    return np.asarray(picture(Image.open(frames / f"{k:04d}.png"), k, scene, camera, head_points(folder), held, clean, scale=scale, legend=legend)).tobytes()


def main():
    global _fonts
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--film", type=Path, help="write this MP4 from all frames")
    parser.add_argument("--still", type=int, help="or finish this one frame ...")
    parser.add_argument("--out", type=Path, help="... and write it here")
    parser.add_argument("--fonts", help="folder with the Lato fonts")
    parser.add_argument("--clean", action="store_true", help="no graphics, only the lens")
    parser.add_argument("--minimal", action="store_true", help="for a still: one slim caption in place of the broadcast graphics")
    parser.add_argument("--quality", type=int, default=16, help="H.264 constant rate factor; lower is better")
    parser.add_argument("--size", help="with --film: write it at this size, for example 1280x720; default: the size of the frames")
    parser.add_argument("--small", type=Path, help="with --still: also a JPEG 1920 pixels wide")
    parser.add_argument("--preview", type=Path, help="with --film: also an animated WebP in real time, every second frame (12.5 a second), 880 pixels wide")
    parser.add_argument("--graphics", type=float, default=1.0, help="size of the graphics; 1.4 for a film that is watched on a phone")
    parser.add_argument("--no-legend", action="store_true", help="the title alone at the top: no subtitle and no key to the rings and ribbons")
    parser.add_argument("--wait", type=float, default=0.0, help="with --film: wait up to this many seconds for frames that are still being rendered")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    _fonts = args.fonts
    scene = json.loads((args.scene / "scene.json").read_text())
    if args.still is not None:
        camera = json.loads((args.frames / "camera.json").read_text())
        image = picture(Image.open(args.frames / f"{args.still:04d}.png"), args.still, scene, camera, head_points(args.scene), clean=args.clean,
                        minimal=args.minimal, scale=args.graphics, legend=not args.no_legend)
        image.save(args.out, quality=95)
        print(f"wrote {args.out}: state {args.still}, t = {scene['screen'][args.still]['t']:.2f} s")
        if args.small:
            small = image.resize((1920, round(1920 * image.size[1] / image.size[0])), Image.Resampling.LANCZOS)
            small.save(args.small, quality=90, optimize=True, progressive=True)
            print(f"wrote {args.small}")
        return
    import imageio_ffmpeg
    count, fps = scene["states"], scene["fps"]
    absent = lambda: [k for k in range(count) if not (args.frames / f"{k:04d}.png").is_file()]
    until = time.time() + args.wait
    while absent() and time.time() < until:
        time.sleep(10)
    missing = absent()
    if missing:
        raise SystemExit(f"{len(missing)} frames are missing, the first is {missing[0]}")
    size = Image.open(args.frames / "0000.png").size
    writer = imageio_ffmpeg.write_frames(str(args.film), size, fps=fps, codec="libx264", macro_block_size=1, pix_fmt_out="yuv420p",
                                         output_params=["-crf", str(args.quality), "-preset", "slow", "-movflags", "+faststart",
                                                        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                                                        "-vf", ("scale=" + args.size.replace("x", ":") + ":flags=lanczos:" if args.size else "scale=")
                                                        + "out_color_matrix=bt709:out_range=tv"])
    writer.send(None)
    look = (args.fonts, args.clean, args.graphics, not args.no_legend)
    jobs = [(args.scene, args.frames, k, 0.0, *look) for k in range(count)]
    jobs += [(args.scene, args.frames, count - 1, (i + 1) / fps, *look) for i in range(round(HOLD * fps))]
    preview, width = [], 880
    with ProcessPoolExecutor(args.workers) as pool:
        for i, data in enumerate(pool.map(_frame, jobs, chunksize=4)):
            writer.send(data)
            if args.preview and i % 2 == 0:
                frame = Image.frombytes("RGB", size, data)
                preview.append(frame.resize((width, round(width * size[1] / size[0])), Image.Resampling.LANCZOS))
    writer.close()
    if preview:
        preview[0].save(args.preview, save_all=True, append_images=preview[1:], duration=round(2000 / fps), loop=0,
                        quality=72, method=5)
        print(f"wrote {args.preview}: {len(preview)} frames, every second one, in real time at {fps / 2:g} a second")
    print(f"wrote {args.film}: {count} states at {fps} a second and a hold of {HOLD:g} s, {size[0]}x{size[1]}")


if __name__ == "__main__":
    main()
