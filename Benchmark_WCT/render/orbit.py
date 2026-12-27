"""Two more shots of a recorded game, with the scene of venue.py unchanged: an orbit round the arena, and a studio shot.

    blender -b --factory-startup --python orbit.py -- --scene DIR --out DIR [--state 0] [--frames 0:125]
    blender -b --factory-startup --python orbit.py -- --mode studio --scene DIR --out DIR --state-from 452 --state-to 470 --count 72

orbit (the default): the camera moves on a circle round the court from --from to --to degrees (0 = east, -90 = south),
easing in and out, and looks at the middle of the arena.  The robots stand as they were at --state.  No rings, ribbons
or texts: an environment shot.

studio: the two robots alone on a black lacquered floor under a key light, two rim lights and a top light, as a product
is filmed.  The motion is the recorded one, from --state-from to --state-to, spread over --count frames (slow motion:
the poses between two recorded states are interpolated, which the published film never does).  The camera drifts round
--target from --from to --to degrees and from --radius to --radius-to.

Frames are written one by one and kept: run again, and only missing frames are rendered.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True      # no cache files beside the scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))
import venue  # noqa: E402


def triple(words):
    return Vector(tuple(float(v) for v in words.split(",")))


def studio(folder, scene, target, power):
    """Nothing but the two robots, a black lacquered floor and four lights."""
    world = bpy.data.worlds.new("studio")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    floor = venue.Shader("studio floor", (0.004, 0.004, 0.005), roughness=0.10, specular=0.5, coat=1.0, coat_roughness=0.03).material
    venue.mesh_object("studio floor", [(-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0)], [(0, 1, 2, 3)], (floor,))
    x, y = target.x, target.y
    aim = (x + 0.45, y, 0.9)
    lights = [venue.area_light("key", (x - 3.0, y - 4.0, 4.2), aim, 3.0, 380 * power, (1.0, 0.97, 0.94)),
              venue.area_light("rim left", (x - 3.4, y + 3.6, 2.0), aim, 0.5, 420 * power, (0.92, 0.96, 1.0), 2.4),
              venue.area_light("rim right", (x + 4.4, y + 3.2, 2.0), aim, 0.5, 420 * power, (0.92, 0.96, 1.0), 2.4),
              venue.area_light("top", (x + 0.45, y + 0.6, 4.6), aim, 2.0, 150 * power, (1.0, 1.0, 1.0)),
              venue.area_light("fill", (x + 4.0, y - 4.5, 1.4), aim, 2.0, 40 * power, (0.9, 0.95, 1.0))]
    for light in lights:
        light.visible_camera = False
    venue.build_robots(folder, scene)
    try:                                   # the floor gets no light of its own: it only mirrors the robots
        lit = bpy.data.collections.new("lit by the studio lights")
        for obj in bpy.context.scene.collection.objects:
            if obj.type == "MESH" and obj.name != "studio floor":
                lit.objects.link(obj)
        for light in lights:
            light.light_linking.receiver_collection = lit
        print(f"studio: {len(lit.objects)} objects are lit, the floor is not", flush=True)
    except Exception as error:             # noqa: BLE001 - an older Blender: the floor is lit too
        print(f"studio: no light linking ({error})", flush=True)


def main():
    p = argparse.ArgumentParser(prog="orbit.py")
    p.add_argument("--mode", choices=("orbit", "studio"), default="orbit")
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--state", type=int, default=0)
    p.add_argument("--state-from", type=float)
    p.add_argument("--state-to", type=float)
    p.add_argument("--frames", default="0:", help="which frames of the shot, as in venue.py")
    p.add_argument("--count", type=int, default=125, help="frames in the whole shot")
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--samples", type=int, default=192)
    p.add_argument("--device", default="CUDA")
    p.add_argument("--fonts", type=Path)
    p.add_argument("--from", dest="start", type=float, default=-128.0)
    p.add_argument("--to", dest="end", type=float, default=-52.0)
    p.add_argument("--radius", type=float, default=13.0)
    p.add_argument("--radius-to", type=float)
    p.add_argument("--height", type=float, default=6.2)
    p.add_argument("--focal", type=float, default=22.0)
    p.add_argument("--fstop", type=float, default=5.6)
    p.add_argument("--target", default="0,-0.6,0.5")
    p.add_argument("--focus", help="x,y,z of what is sharp; default: the target")
    p.add_argument("--shutter", type=float, default=0.0)
    p.add_argument("--power", type=float, default=1.0)
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--court", help="r,g,b: the colour of the floor inside the lines (the dark stage of the 2017 arena)")
    p.add_argument("--lawn", action="store_true", help="a lawn instead of the hall's floor covering (the garden arena of 2021)")
    p.add_argument("--no-truss", action="store_true", help="the lighting truss is not seen by the camera (for a camera above it)")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    scene = json.loads((args.scene / "scene.json").read_text())
    args.fps, args.noise = scene["fps"], 0.012
    target = triple(args.target)
    focus = triple(args.focus) if args.focus else target
    bpy.ops.wm.read_factory_settings(use_empty=True)
    used = venue.set_up_render(args)
    if args.mode == "studio":
        studio(args.scene, scene, target, args.power)
    else:
        floor = triple(args.court) if args.court else venue.own_floor(scene.get("field", ""))
        colour = {"court": floor} if floor else {}
        venue.build_hall(args.fonts, args.power, tuple(scene.get("half", (6.0, 6.0))), lawn=args.lawn, **colour)
        venue.build_arena(scene["arena"], scene.get("field", ""))
        venue.build_boundary(scene["arena"])
        venue.build_robots(args.scene, scene)
        if args.no_truss and "truss" in bpy.data.objects:
            bpy.data.objects["truss"].visible_camera = False
    s = bpy.context.scene
    camera = venue.link(bpy.data.objects.new("camera", bpy.data.cameras.new("camera")))
    s.camera, camera.data.sensor_width, camera.data.clip_end, camera.data.lens = camera, 36.0, 200.0, args.focal
    camera.data.dof.use_dof, camera.data.dof.aperture_fstop = args.fstop > 0, max(args.fstop, 0.1)
    centre = target if args.mode == "studio" else Vector((0.0, 0.0, 0.0))      # the orbit goes round the middle of the court
    s.frame_set(args.state)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = venue.numbers(args.frames, args.count)
    print(f"{args.mode}: {len(frames)} of {args.count} frames at {args.size} on {used}", flush=True)
    for k in frames:
        path = args.out / f"{k:04d}.png"
        if path.exists():
            continue
        share = k / max(args.count - 1, 1)
        if args.mode == "studio":
            state = args.state_from + (args.state_to - args.state_from) * share
            s.frame_set(int(math.floor(state)), subframe=state - math.floor(state))
            turn = share                                         # a steady drift: the shot is cut in and out of
        else:
            turn = 0.5 - 0.5 * math.cos(math.pi * share)         # easing in and out
        angle = math.radians(args.start + (args.end - args.start) * turn)
        radius = args.radius + ((args.radius_to if args.radius_to is not None else args.radius) - args.radius) * turn
        eye = Vector((centre.x + radius * math.cos(angle), centre.y + radius * math.sin(angle), args.height))
        d = target - eye
        venue.aim(camera, eye, math.atan2(d.x, d.y), math.atan2(d.z, math.hypot(d.x, d.y)), args.focal)
        camera.data.dof.focus_distance = (focus - eye).length
        part = args.out / f".{k:04d}.part.png"
        s.render.filepath = str(part)
        bpy.ops.render.render(write_still=True)
        part.replace(path)
        print(f"frame {k} done", flush=True)


if __name__ == "__main__":
    main()
