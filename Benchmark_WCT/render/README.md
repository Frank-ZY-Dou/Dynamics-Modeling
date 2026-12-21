# render: the photographic replay

Three steps turn a recorded game into the film and stills in [`../media`](../media). Nothing about the game is drawn by
hand: the pose of every robot link comes from the recorded states by forward kinematics, every board and tube from the
model the game was played in, and every number on the picture from the record.

| step | script | needs | what it does |
|---|---|---|---|
| 1 | `export_scene.py` | MuJoCo 3.16.0, numpy | link poses for every state, the arena's parts, the numbers on screen, and the visual shells of the G1 in their link frames |
| 2 | `venue.py` | Blender 4.2 to 4.5 | the hall, materials, lights and camera; one image per recorded state, in Cycles |
| 3 | `overlay.py` | numpy, Pillow, imageio-ffmpeg | the broadcast graphics, a lens glow and vignette, and the MP4 |

```bash
python render/export_scene.py --states records/match1_wct_arena/g34_sonnet_vs_opus_seed5.npz \
    --decisions records/match1_wct_arena/g34_sonnet_vs_opus_seed5.decisions.jsonl \
    --result records/match1_wct_arena/g34_sonnet_vs_opus_seed5.result.json \
    --model records/match1_wct_arena/wct.mjb --out runs/scene --g1 PATH/TO/unitree_g1/g1.xml
blender -b --factory-startup --python render/venue.py -- --scene runs/scene --out runs/frames --frames 0:471 --device CUDA
python render/overlay.py --scene runs/scene --frames runs/frames --film runs/benchmark_wct_g34.mp4
python render/overlay.py --scene runs/scene --frames runs/frames --still 237 --out runs/still.png
```

`--g1` takes the MJCF of a Unitree G1 with visual meshes, for example `unitree_g1/g1_mjx.xml` of
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) or `asset_zoo/robots/unitree_g1/xmls/g1.xml` of
[mjlab](https://github.com/mujocolab/mjlab) (the one used here). The meshes are Unitree's (BSD 3-Clause). The script
fails unless every link frame and joint of that model equals the recorded robot's, so the shells sit exactly where the
simulated robot was.

What is real and what is invented:

- **From the record.** Every frame shows one recorded state, 25 a second, in real time. Motion blur spreads it over
  0.28 of a frame, by interpolating between neighbouring states. The arena's boards, tubes and panels have the sizes
  and places of the simulation. The rings are the points the models named, the ribbons where each robot was in the
  last 2 s.
- **Invented.** The hall (floor, stands, screens, truss, lights) and every material. The simulation's boundary walls,
  2 m high and 1 m outside the line, are clear panels, but for the one between the camera and the court.
- **Cameras.** `broadcast` keeps both robots in the picture from a fixed spot high on the south stand; `close-both`,
  `close-chaser` and `close-evader` do the same with a long lens; `original` is the camera of the plain replay of
  `benchmark/film.py`, for comparison.

A 1920 x 1080 frame at 256 samples takes about 20 s on an NVIDIA A100 (CUDA or OptiX), after Cycles has compiled its
kernels once for the card.
