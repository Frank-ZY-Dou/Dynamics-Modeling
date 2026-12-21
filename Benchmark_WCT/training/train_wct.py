#!/usr/bin/env python3
"""`svm train` with the settings of one of our runs on the WCT-like terrain (see make_clips.py).

    python training/train_wct.py KIND [flags of svm train]          KIND: plain, clean or robust
    python training/train_wct.py KIND --show [flags]                print what would be trained, and stop

  plain    the recipe `ours` of SVM, unchanged
  clean    the same with a depth camera without noise.  The noise model drops 70 % of the pixels on edges against a
           far background, which is all that a thin board shows from a distance; our matches are simulated
  robust   clean, with randomized motor gains and pushes of up to 0.3 m/s every 1 to 3 s: two robots will collide

Runs in the environment of SVM's repository and changes nothing there.
"""
import sys
from dataclasses import replace

from supervisualmimic.scripts import train

KINDS = ("plain", "clean", "robust")
PUSH = {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (-0.05, 0.05),
        "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.3, 0.3)}
CONTACTS = 480                     # per robot; SVM has 320, for clips with fewer and smaller boxes


def settings(kind, args):
    """Change a parsed command line into one of KINDS."""
    args.env.sim.nconmax = max(args.env.sim.nconmax or 0, CONTACTS)
    if kind != "plain":
        vision = args.runner.tasks.vision
        camera = replace(vision.camera, noise=replace(vision.camera.noise, enabled=False))
        args.runner.tasks = replace(args.runner.tasks, vision=replace(vision, camera=camera))
    if kind == "robust":
        push = args.env.events["push_robot"]
        push.interval_range_s = (1.0, 3.0)
        push.params["velocity_range"] = dict(PUSH)


def describe(recipe, task, args):
    print(f"recipe {recipe.name}, task {task}")
    print(f"clips {args.motion_file}")
    print(f"robots {args.num_envs}, iterations {args.runner.max_iterations}, seed {args.env.seed}, "
          f"snapshots every {args.runner.snapshot_interval}, starts from {args.runner.init_from}")
    print(f"contacts per robot {args.env.sim.nconmax}, rows {args.env.sim.njmax}")
    print(f"camera {args.runner.tasks.vision.camera}")
    print(f"robots by encoder {args.runner.slot_mix}")
    for name, term in args.env.events.items():
        print(f"event {name}: {term.mode} {getattr(term, 'interval_range_s', None)} {term.params}")
    print(f"versions {args.env.commands['motion'].variants}, sampling {args.env.commands['motion'].sampling_mode}")
    print({name: term.params for name, term in args.env.terminations.items()})


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in KINDS:
        raise SystemExit(__doc__)
    kind, flags = sys.argv[1], sys.argv[2:]
    show = "--show" in flags
    flags = ["--recipe", "robust" if kind == "robust" else "ours", *(f for f in flags if f != "--show")]
    parse = train.parse

    def parse_ours(argv):
        recipe, task, args = parse(argv)
        settings(kind, args)
        return recipe, task, args

    if show:
        describe(*parse_ours(flags))
        return
    train.parse = parse_ours
    train.main(flags)


if __name__ == "__main__":
    main()
