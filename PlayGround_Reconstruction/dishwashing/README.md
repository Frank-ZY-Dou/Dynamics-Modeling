# Dishwashing

Open [inspect.html](inspect.html) locally with the `media/` and `results/` folders alongside it. Select a plate or use the arrow keys to step through the recorded run. **Press** and **Lift** show the sponge at frames 30 and 318.

## Replay

The recorded run used Python 3.11 and MuJoCo 3.3.1. Supply the robot models separately.

- `G1_XML` points to `mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml` from [mjlab 1.6.0](https://pypi.org/project/mjlab/1.6.0/). Keep the adjacent `assets/` directory.
- `WUJI_DIR` points to the [Wuji Hand 2.2 body directory](https://github.com/wuji-technology/wuji-description/tree/ffeb47f18545e135abba4386ff745c940cb8ce28/hand2/hand2_2/body) containing `mjcf/` and `meshes/`. The [model check](results/wuji_check.json) verifies 56 source files in total, plus 20 joints and 27 rendered meshes on each hand.

Run from this directory in a fresh Python environment.

```bash
python -m pip install -r requirements.txt
export G1_XML=/path/to/unitree_g1/xmls/g1.xml
export WUJI_DIR=/path/to/hand2/hand2_2/body
bash replay.sh
```

The script creates a new `run/` directory and stops if it already exists. It rebuilds the motion from [joint command parameters](inputs/commands.json), then checks the replay, releases, residue and foam deformation. The fitted [camera](inputs/pose.npz) and [plate marks](inputs/observations.json) are used for rendering and scoring. Small numerical differences across platforms can change contact outcomes.

To render the three videos in `run/publish/`, use Blender 4.5.14, FFmpeg with libx264 and the DejaVu fonts.

```bash
python -m pip install "Pillow>=10.1" opencv-python-headless
bash render.sh
```

## Reading the results

- **Timing.** A 0.56 s lead-in puts the first plate in flight at frame zero. The moving and fixed cameras share 350 exposures at 30 fps. The first grip uses 300 samples/s played at 30 fps.
- **Release.** After the plate clears the stack in a pinch, ten consecutive steps without hand, arm or sponge contact mark separation. [Every subsequent step](results/release.csv) is checked at 1,800 Hz, including zero-load contacts.
- **Motion.** [Tracked centres](results/tracks.csv) use native image coordinates. The 55 marks flagged `held_out` were excluded from the motion score during tuning. [Landing offsets](results/landings.csv) use the same estimated first-contact point for impact and rest.
- **Surface.** A free rigid body with 84 compliant contact sites drives the [one-way foam solve](results/foam_check.json) at 300 Hz. The [film estimate](results/release.json) integrates pressure and slip on the upper face before rinsing. A residual below half an 8-bit level counts as visually clear.
