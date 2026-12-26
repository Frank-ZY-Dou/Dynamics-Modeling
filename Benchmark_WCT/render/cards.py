#!/usr/bin/env python3
"""Draws the cards of the brains or of the cerebellums: one picture each, and all of them side by side.

    python benchmark/leaderboard.py --cards cards.json [--layer cerebellums]
    python render/cards.py --data cards.json --portraits DIR --fonts DIR --out DIR [--sheet 3]

A portrait is a picture with an alpha channel, DIR/<name>.png: the robot in the entrant's colour, in a stride it took in one of
its recorded games.  An entrant without one gets a card without a robot.  Fonts: Archivo.ttf and MartianMono.ttf, both under
the SIL Open Font License, not part of this repository.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H, Z = 1080, 1560, 2                                        # the card in pixels, and how much larger it is drawn
INK, SOFT, FAINT, DARK = (244, 241, 234), (190, 194, 206), (133, 139, 155), (9, 10, 16)
BIG, SMALL = (("chase", "Chase"), ("run", "Run")), (("thinking", "Thinking speed"), ("answers", "Valid answers"), ("footing", "On its feet"))
_fonts = {}


def rgb(colour):
    return tuple(int(colour.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))


def font(folder, size, weight=400, width=100, mono=False):
    key = (size, weight, width, mono)
    if key not in _fonts:
        f = ImageFont.truetype(str(Path(folder) / ("MartianMono.ttf" if mono else "Archivo.ttf")), round(size * Z))
        axes = [(a["name"].decode() if isinstance(a["name"], bytes) else a["name"]) for a in f.get_variation_axes()]
        f.set_variation_by_axes([weight if "eight" in a else width for a in axes])
        _fonts[key] = f
    return _fonts[key]


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


class Card:
    def __init__(self, fonts):
        self.fonts, self.im = fonts, Image.new("RGBA", (W * Z, H * Z), (*DARK, 255))

    def over(self, paint, blur=0):
        layer = Image.new("RGBA", self.im.size)
        paint(ImageDraw.Draw(layer))
        self.im.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur * Z)) if blur else layer)

    def wide(self, words, size, weight=400, width=100, mono=False, track=0.0):
        return font(self.fonts, size, weight, width, mono).getlength(words) / Z + track * size * max(len(words) - 1, 0)

    def text(self, x, y, words, size, weight=400, width=100, mono=False, colour=INK, alpha=1.0, anchor="l", track=0.0, stroke=0.0, blur=0):
        """Text with its baseline at y; anchor l, m or r."""
        f, w = font(self.fonts, size, weight, width, mono), self.wide(words, size, weight, width, mono, track)
        x -= {"l": 0, "m": w / 2, "r": w}[anchor]

        def paint(d):
            at = x * Z
            for ch in (words if track else [words]):
                if stroke:
                    d.text((at, y * Z), ch, font=f, anchor="ls", fill=(0, 0, 0, 0), stroke_width=round(stroke * Z), stroke_fill=(*colour, round(255 * alpha)))
                    d.text((at, y * Z), ch, font=f, anchor="ls", fill=(0, 0, 0, 0))
                else:
                    d.text((at, y * Z), ch, font=f, anchor="ls", fill=(*colour, round(255 * alpha)))
                at += f.getlength(ch) + track * size * Z
        self.over(paint, blur)
        return w

    def outline(self, x, y, words, size, weight, width, colour, alpha, line, fill=0.0, track=0.0):
        """Letters as a line of the given thickness, and a little of the colour inside."""
        f = font(self.fonts, size, weight, width)
        shape = Image.new("L", self.im.size)
        d, at = ImageDraw.Draw(shape), x * Z
        for ch in words:
            d.text((at, y * Z), ch, font=f, anchor="ls", fill=255)
            at += f.getlength(ch) + track * size * Z
        inner = shape.filter(ImageFilter.GaussianBlur(line * Z * 0.6)).point(lambda v: 255 if v > 250 else 0).filter(ImageFilter.GaussianBlur(0.8))
        rim = ImageChops.subtract(shape, inner)
        for mask, a in ((shape, fill), (rim, alpha)):
            if a:
                layer = Image.new("RGBA", self.im.size, (*colour, 0))
                layer.putalpha(mask.point(lambda v, a=a: round(v * a)))
                self.im.alpha_composite(layer)

    def field(self, alpha, colour):
        """A layer of one colour with its alpha from an array (H, W) of 0 to 1, given at the card's size."""
        a = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(self.im.size, Image.BILINEAR)
        layer = Image.new("RGBA", self.im.size, (*colour, 0))
        layer.putalpha(a)
        self.im.alpha_composite(layer)

    def bar(self, x, y, w, h, share, colour, tick=None):
        r = h / 2 * Z
        self.over(lambda d: d.rounded_rectangle([x * Z, y * Z, (x + w) * Z, (y + h) * Z], r, fill=(*INK, 34)))
        if share > 0:
            self.over(lambda d: d.rounded_rectangle([x * Z, y * Z, (x + max(h, w * share)) * Z, (y + h) * Z], r, fill=(*colour, 255)))
        if tick is not None:
            t = x + w * tick
            self.over(lambda d: d.rounded_rectangle([(t - 2) * Z, (y - 9) * Z, (t + 2) * Z, (y + h + 9) * Z], 2 * Z, fill=(*INK, 235)))


def draw(entry, portrait, fonts, rules):
    c, card = rgb(entry["colour"]), Card(fonts)
    pale = mix(c, INK, 0.35)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    # the ground: the colour comes from the upper right and is gone where the numbers are
    card.field(np.clip(1.05 - y / 1130, 0, 1) ** 1.3 * 0.34, c)
    card.field(np.exp(-(((x - 640) / 470) ** 2 + ((y - 520) / 480) ** 2)) * 0.62, c)
    # three slanted bands, as on the side of a car
    lean = x + 0.42 * (y - 760)
    for left, broad, a in ((-40, 190, 0.20), (215, 60, 0.28), (330, 22, 0.40)):
        band = np.clip(lean - left, 0, 1.5) / 1.5 * np.clip(left + broad - lean, 0, 1.5) / 1.5
        card.field(band * a * np.clip(1.18 - y / 1000, 0, 1), pale)
    # the code behind the robot
    code = entry["code"]
    size = 430
    while card.wide(code, size, 900, 125, track=-0.03) > W - 70:
        size -= 6
    cw = card.wide(code, size, 900, 125, track=-0.03)
    card.outline((W - cw) / 2, 800, code, size, 900, 125, pale, 0.55, 3.2, fill=0.10, track=-0.03)
    # the robot
    if portrait is not None:
        p = Image.open(portrait).convert("RGBA")
        box = p.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
        p = p.crop(box)
        tall = 985
        scale = min(tall * Z / p.height, 860 * Z / p.width)
        p = p.resize((round(p.width * scale), round(p.height * scale)), Image.LANCZOS)
        # its middle is the torso's, not the box's: legs and arms reach out on one side
        alpha = np.asarray(p.getchannel("A"), dtype=np.float32)
        band = alpha[int(p.height * 0.12):int(p.height * 0.42)]
        middle = float((band.sum(0) * np.arange(p.width)).sum() / max(band.sum(), 1))
        at = (round(entry.get("at", 600) * Z - middle), round(1128 * Z) - p.height)
        glow = Image.new("RGBA", card.im.size)
        solid = Image.new("RGBA", p.size, (*pale, 0))
        solid.putalpha(p.getchannel("A").point(lambda v: round(v * 0.55)))
        glow.paste(solid, at)
        card.im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(26 * Z)))
        layer = Image.new("RGBA", card.im.size)
        layer.paste(p, at)
        card.im.alpha_composite(layer)
    # the lower part, where the numbers stand
    card.field(np.clip((y - 880) / 165, 0, 1) ** 1.2, DARK)
    # the overall number
    card.text(62, 92, "OVERALL", 27, 560, 100, True, pale, track=0.08)
    card.text(50, 300, str(entry["overall"]), 252, 850, 116, colour=INK, track=-0.045)
    card.text(W - 62, 92, entry["maker"].upper(), 27, 500, 100, True, SOFT, anchor="r", track=0.04)
    # the name, without what stands in brackets behind it
    name, size = entry["title"].split(" (the ")[0], 104
    while card.wide(name, size, 800, 118, track=-0.022) > W - 124:
        size -= 2
    card.text(60, 1078, name, size, 800, 118, colour=INK, track=-0.022)
    # its two abilities, which make the number above
    for k, (key, label) in enumerate(BIG):
        x0, w = 62 + k * 498, 458
        card.text(x0, 1156, label, 36, 560, 104, colour=SOFT)
        card.text(x0 + w, 1176, str(entry[key]), 92, 780, 112, colour=INK, anchor="r", track=-0.03)
        card.bar(x0, 1206, w, 14, entry[key] / 100, c, rules[key] / 100)
    # and what else can be said of it
    for k, (key, label) in enumerate(entry.get("small", SMALL)):
        x0, w, v = 62 + k * 332, 292, entry.get(key)
        card.text(x0, 1296, label, 32, 500, 98, colour=SOFT)
        card.text(x0, 1364, "–" if v is None else str(v), 62, 720, 110, colour=INK, track=-0.02)
        card.bar(x0, 1386, w, 9, (v or 0) / 100, mix(c, DARK, 0.18))
    card.over(lambda d: d.line([(62 * Z, 1440 * Z), ((W - 62) * Z, 1440 * Z)], fill=(*INK, 44), width=Z))
    card.over(lambda d: d.rounded_rectangle([62 * Z, 1474 * Z, 66 * Z, 1500 * Z], 2 * Z, fill=(*INK, 235)))
    card.text(80, 1497, entry.get("mark", "the fixed rules, whom everyone plays"), 27, 450, 100, colour=SOFT)
    card.text(W - 62, 1497, "RobotWCT", 32, 760, 118, colour=INK, anchor="r", track=-0.01)
    # the edge
    edge = Image.new("L", card.im.size)
    ImageDraw.Draw(edge).rounded_rectangle([1.5 * Z, 1.5 * Z, (W - 1.5) * Z, (H - 1.5) * Z], 54 * Z, outline=255, width=3 * Z)
    fall = Image.fromarray((np.clip(1.15 - (0.35 * x / W + y / H), 0.16, 1) * 255).astype(np.uint8)).resize(card.im.size, Image.BILINEAR)
    layer = Image.new("RGBA", card.im.size, (*pale, 0))
    layer.putalpha(ImageChops.multiply(edge, fall))
    card.im.alpha_composite(layer)
    whole = Image.new("L", card.im.size)
    ImageDraw.Draw(whole).rounded_rectangle([0, 0, W * Z - 1, H * Z - 1], 56 * Z, fill=255)
    card.im.putalpha(whole)
    return card.im.resize((W, H), Image.LANCZOS)


def sheet(cards, columns, fonts, ground=(5, 6, 11)):
    """All cards side by side, for a post or a slide."""
    gap, rows = 46, math.ceil(len(cards) / columns)
    out = Image.new("RGB", (columns * W + (columns + 1) * gap, rows * H + (rows + 1) * gap), ground)
    for k, im in enumerate(cards):
        r = k // columns
        n = min(columns, len(cards) - r * columns)
        left = (out.width - (n * W + (n - 1) * gap)) // 2
        out.paste(im, (left + (k - r * columns) * (W + gap), gap + r * (H + gap)), im)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--portraits", type=Path, required=True)
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sheet", type=int, default=4, help="cards in a row of the picture with all of them")
    p.add_argument("--scale", type=float, default=0.5, help="how large that picture is, 1 being the cards' own size")
    p.add_argument("--only")
    args = p.parse_args()
    entries = json.loads(args.data.read_text())
    rules = next(e for e in entries if e.get("reference"))        # the one that has 50 by construction: the marks on the bars
    args.out.mkdir(parents=True, exist_ok=True)
    done = []
    for e in entries:
        if args.only and e["name"] not in args.only.split(","):
            continue
        path = args.portraits / f"{e['name']}.png"
        im = draw(e, path if path.is_file() else None, args.fonts, rules)
        im.save(args.out / f"{e['name']}.png")
        done.append(im)
        print(e["name"], e["overall"], im.size, "" if path.is_file() else "NO PORTRAIT", flush=True)
    if len(done) > 1:
        s = sheet(done, args.sheet, args.fonts)
        s.resize((round(s.width * args.scale), round(s.height * args.scale)), Image.LANCZOS).save(args.out / "all.png")


if __name__ == "__main__":
    main()
