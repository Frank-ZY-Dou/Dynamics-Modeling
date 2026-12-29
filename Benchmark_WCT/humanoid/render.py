"""Films of a simulation without OpenGL: every pixel is a ray cast by MuJoCo itself on the CPU.

`film` writes <stem>.mp4 and <stem>.png, a sheet of twelve frames.  It needs only numpy, Pillow and the ffmpeg
binary that imageio-ffmpeg brings along.  With `info` the picture also says who plays, how fast each robot goes and how
far apart they are, and shows where each has been in the last 2 s and the point its player named (a ring).
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

import processes

WIDTH, HEIGHT = 800, 448                     # multiples of 16, as the video codec wants them
LIGHT = np.array([4.0, -6.0, 14.0])
SKY = np.array([0.80, 0.84, 0.89])
VIEW = {"eye": (0.0, -13.5, 10.5), "target": (0.0, -0.4, 0.2), "fovy": 43.0}

INK = {"chaser": (200, 45, 35), "evader": (40, 90, 200)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

_model, _data, _view, _size = None, None, None, (WIDTH, HEIGHT)


def _colours(model, geom, points):
    """Base colour of what each ray met."""
    colour = np.empty((len(geom), 3))
    material = model.geom_matid[geom]
    plain = material < 0
    colour[plain] = model.geom_rgba[geom[plain], :3]
    colour[~plain] = model.mat_rgba[material[~plain], :3]
    plane = model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE
    tile = (np.floor(points[plane, 0]) + np.floor(points[plane, 1])) % 2
    colour[plane] = np.where(tile[:, None] > 0, [0.86, 0.87, 0.89], [0.79, 0.80, 0.83])
    return colour


def _cast(model, data, origin, directions, normals=None):
    count = len(directions)
    geom, distance = np.zeros(count, dtype=np.int32), np.zeros(count)
    hidden = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walls")    # the boundary walls: solid, never drawn
    mujoco.mj_multiRay(model, data, origin, directions.flatten(), None, 1, hidden, geom, distance, normals, count,
                       mujoco.mjMAXVAL)
    return geom, distance


def camera(eye, target, fovy, height):
    """(eye, forward, right, up, tangent per pixel)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return eye, forward, right, np.cross(right, forward), math.tan(math.radians(fovy) / 2) / (height / 2)


def picture(model, data, eye, target, fovy, width=WIDTH, height=HEIGHT):
    """An RGB image (height, width, 3) of uint8."""
    eye, forward, right, up, scale = camera(eye, target, fovy, height)
    v, u = np.meshgrid(np.arange(height) + 0.5 - height / 2, np.arange(width) + 0.5 - width / 2, indexing="ij")
    rays = forward + scale * (u.reshape(-1, 1) * right - v.reshape(-1, 1) * up)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    normals = np.zeros(3 * len(rays))
    geom, distance = _cast(model, data, eye, rays, normals)
    image = np.tile(SKY, (len(rays), 1))
    hit = np.flatnonzero((distance >= 0.0) & (geom >= 0))
    if len(hit):
        points = eye + distance[hit, None] * rays[hit]
        normal = normals.reshape(-1, 3)[hit]
        normal = np.where((normal * rays[hit]).sum(axis=1, keepdims=True) > 0.0, -normal, normal)
        to_light = LIGHT - points
        reach = np.linalg.norm(to_light, axis=1)
        facing = ((normal * to_light).sum(axis=1) / reach).clip(min=0.0)
        _, seen = _cast(model, data, LIGHT, -to_light / reach[:, None])
        lit = (seen < 0.0) | (seen > reach - 0.02)
        image[hit] = _colours(model, geom[hit], points) * (0.42 + 0.58 * facing * lit)[:, None]
    return (255 * image.clip(0.0, 1.0)).astype(np.uint8).reshape(height, width, 3)


def _start(path, view, size=(WIDTH, HEIGHT)):
    global _model, _data, _view, _size
    _model = mujoco.MjModel.from_binary_path(str(path))
    _data = mujoco.MjData(_model)
    _view, _size = view, size


def _frame(qpos):
    _data.qpos[:] = qpos
    mujoco.mj_forward(_model, _data)
    return picture(_model, _data, **_view, width=_size[0], height=_size[1])


def annotate(image, k, states, fps, info, view, size):
    """Write on frame k what `info` tells: {"names": {robot: player}, "goals": [(second, robot, (x, y) or None)],
    "end": (second, text), "title": text}.  The robots' free joints come first in their halves of a state."""
    from PIL import Image, ImageDraw, ImageFont
    big, mid, small = ((ImageFont.truetype(FONT, n) if Path(FONT).exists() else ImageFont.load_default(n)) for n in (28, 20, 15))
    eye, forward, right, up, scale = camera(view["eye"], view["target"], view["fovy"], size[1])

    def pixels(points):
        d = np.asarray(points, float) - eye
        depth = d @ forward
        return [(float(size[0] / 2 + a / scale), float(size[1] / 2 - b / scale)) for a, b in zip(d @ right / depth, d @ up / depth)]
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw, half, t = ImageDraw.Draw(layer), states.shape[1] // 2, k / fps
    longest = max(draw.textlength(f"{name}: {player}, 0.0 m/s", font=mid) for name, player in info["names"].items())
    draw.rounded_rectangle([12, 12, max(470, 40 + longest), 122], radius=10, fill=(255, 255, 255, 215))
    draw.text((26, 16), f"t = {t:5.2f} s", fill=(30, 30, 30, 255), font=big)
    places = {name: states[: k + 1, i * half: i * half + 2] for i, name in enumerate(info["names"])}
    if len(places) == 2:
        a, b = places.values()
        draw.text((250, 24), f"gap {math.dist(a[-1], b[-1]):.2f} m", fill=(30, 30, 30, 255), font=mid)
    for i, (name, player) in enumerate(info["names"].items()):
        ink, been = INK.get(name, (60, 60, 60)), places[name][-(2 * fps + 1):]
        back = been[max(0, len(been) - 1 - round(0.4 * fps))]
        speed = math.dist(been[-1], back) / max(0.4, 1 / fps) if len(been) > 0.4 * fps else 0.0
        draw.text((26, 56 + 30 * i), f"{name}: {player}, {speed:.1f} m/s", fill=ink + (255,), font=mid)
        if len(been) > 1:
            draw.line(pixels([(x, y, 0.02) for x, y in been]), fill=ink + (150,), width=3, joint="curve")
        named = [point for when, who, point in info.get("goals", ()) if who == name and when <= t + 1e-6]
        if named and named[-1] is not None:
            gx, gy = named[-1]
            draw.line(pixels([(gx + 0.25 * math.cos(w), gy + 0.25 * math.sin(w), 0.02) for w in np.linspace(0, 2 * math.pi, 33)]),
                      fill=ink + (230,), width=3, joint="curve")
    if info.get("end") and t >= info["end"][0] - 1.0 / fps:
        text = info["end"][1]
        wide = draw.textlength(text, font=big)
        draw.rounded_rectangle([size[0] / 2 - wide / 2 - 16, 16, size[0] / 2 + wide / 2 + 16, 60], radius=9, fill=(30, 30, 30, 230))
        draw.text((size[0] / 2 - wide / 2, 20), text, fill=(255, 255, 255, 255), font=big)
    if info.get("title"):
        draw.text((size[0] - 14 - draw.textlength(info["title"], font=small), size[1] - 24), info["title"], fill=(40, 40, 40, 255), font=small)
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def film(model_path, states, stem, fps=25, view=None, workers=8, info=None):
    """Film the `states` (frames, nq) of a saved model; `info`: see `annotate` (the film is then 1280 x 720, and holds
    its last picture for a second)."""
    import imageio_ffmpeg
    from PIL import Image, ImageDraw
    view, (WIDTH, HEIGHT) = view or VIEW, (1280, 720) if info else (globals()["WIDTH"], globals()["HEIGHT"])
    if info:
        states = np.concatenate([states, np.repeat(states[-1:], fps, axis=0)])
    with processes.pool(workers, _start, (str(model_path), view, (WIDTH, HEIGHT))) as pool:
        writer = imageio_ffmpeg.write_frames(f"{stem}.mp4", (WIDTH, HEIGHT), fps=fps, quality=7)
        writer.send(None)
        chosen = set(np.linspace(0, len(states) - 1, 12).astype(int).tolist())
        sheet = Image.new("RGB", (4 * WIDTH // 2, 3 * HEIGHT // 2))
        count = 0
        for i, array in enumerate(pool.map(_frame, states.astype(np.float64), chunksize=4)):
            image = Image.fromarray(array)
            if info:
                image = annotate(image, i, states, fps, info, view, (WIDTH, HEIGHT))
            else:
                ImageDraw.Draw(image).text((10, 8), f"{i / fps:5.2f} s", fill=(20, 20, 20))
            writer.send(image.tobytes())
            if i in chosen:
                half = image.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.LANCZOS)
                sheet.paste(half, ((count % 4) * WIDTH // 2, (count // 4) * HEIGHT // 2))
                count += 1
        writer.close()
    sheet.save(f"{stem}.png")
    print(f"  wrote {Path(stem).name}.mp4 and .png: {len(states)} frames")
