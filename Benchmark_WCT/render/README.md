# render: the photographic replay

Three steps turn a recorded game into the film and stills in [`../media`](../media). Nothing about the game is drawn by
hand: the pose of every robot link comes from the recorded states by forward kinematics, every board and tube from the
model the game was played in, and every number on the picture from the record.

| step | script | needs | what it does |
|---|---|---|---|
| 1 | `export_scene.py` | MuJoCo 3.16.0, numpy | link poses for every state, the arena's parts, the numbers on screen, and the visual shells of the G1 in their link frames |
| 2 | `venue.py` | Blender 4.2 to 4.5 | the hall, materials, lights and camera; one image per recorded state, in Cycles |
| 3 | `overlay.py` | numpy, Pillow, imageio-ffmpeg | the broadcast graphics, a lens glow and vignette, and the MP4 |
| | `director.py` | numpy, Pillow | before step 2, if wished: where several cameras stand, a few metres from the robots, and when the film cuts from one to the next |
| | `cards.py` | numpy, Pillow | the cards of the brains and of the cerebellums from the scores of `benchmark/leaderboard.py --cards`, with a portrait for each |
| | `orbit.py` | Blender 4.2 to 4.5 | in place of step 2: a camera on a circle round the arena with the robots as they were at one state, or the two robots alone in a studio |

```bash
python render/export_scene.py --states records/match1_wct_arena/g34_sonnet_vs_opus_seed5.npz \
    --decisions records/match1_wct_arena/g34_sonnet_vs_opus_seed5.decisions.jsonl \
    --result records/match1_wct_arena/g34_sonnet_vs_opus_seed5.result.json \
    --model records/match1_wct_arena/wct.mjb --out runs/scene --g1 PATH/TO/unitree_g1/g1.xml
blender -b --factory-startup --python render/venue.py -- --scene runs/scene --out runs/frames --frames 0:471 --device CUDA
python render/overlay.py --scene runs/scene --frames runs/frames --film runs/benchmark_wct_g34.mp4
python render/overlay.py --scene runs/scene --frames runs/frames --still 237 --out runs/still.png
```

The film at the top of the [front page](../README.md) is game 23 of the exam of Qwen3.8-27B, cut from four cameras that `director.py` placed:

```bash
G=records/exam/qwen38/g23_rules_vs_qwen38_seed921449
python render/export_scene.py --states $G.npz --decisions $G.decisions.jsonl --result $G.result.json \
    --model records/exam/qwen38/wct.mjb --out runs/scene23 --g1 PATH/TO/unitree_g1/g1.xml
python render/director.py runs/scene23 runs/scene23/shots.json --draw runs/shots.png --shortest 4 --longest 8.5 --opening 4.2
blender -b --factory-startup --python render/venue.py -- --scene runs/scene23 --out runs/frames23 --shots runs/scene23/shots.json \
    --fstop 5.6 --samples 128 --device CUDA
python render/overlay.py --scene runs/scene23 --frames runs/frames23 --film runs/robotwct_v2_qwen38.mp4 --graphics 1.3 --no-legend
```

`--g1` takes the MJCF of a Unitree G1 with visual meshes, for example `unitree_g1/g1_mjx.xml` of
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) ([Zakka, Tassa and MuJoCo Menagerie Contributors, 2022](../docs/REFERENCES.md#zakka2022)) or `asset_zoo/robots/unitree_g1/xmls/g1.xml` of
[mjlab](https://github.com/mujocolab/mjlab) (the one used here; [Zakka et al., 2026](../docs/REFERENCES.md#zakka2026)). The meshes are Unitree's (BSD 3-Clause). The script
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
  `benchmark/film.py`, for comparison. `--shots` takes a cut from several cameras, as `director.py` writes it: each
  stands where the file says for the states it names, anywhere in the hall, and its operator keeps both robots in the
  picture as the broadcast camera's does. The script looks for places from which boards and tubes hide little of the
  two robots, and for a cut that changes the view when it changes the camera; `--draw` shows its choice on the plan.
  `overlay.py --graphics 1.3` draws the graphics larger, for a film that is watched on a phone.

A 1920 x 1080 frame at 256 samples takes about 20 s on an NVIDIA A100 (CUDA or OptiX), after Cycles has compiled its
kernels once for the card.

## The arenas

The hall is built round whatever arena a game was played in. `export_scene.py` reads the size of the competition area
from the arena's lines and gives every painted part (lines, lanes, dots, a mat, a panel) its colour from the arena
file; `venue.py` moves the stands, the boards, the truss and the lights out with the area, so the 12 m hall of the
film is the same hall round the 8 m Quad, the arenas of 2021, 2017 and 2016, a kabaddi court, a kho-kho field or a parkour
park. A sponsor's print on a board (a box of the arena file that nothing can touch) is drawn as paint in the file's
colour, and an arena without painted lines (2021, 2016) is drawn at the size its file gives. Of the arena of 2017 it
draws the boards in the file's own colour (boxes whose material is named `painted` or `banner`), the tubes as
galvanized steel and, where asked (`orbit.py --court`), the floor inside the lines dark, as the stage was; the arena of
2021 can stand on a lawn (`orbit.py --lawn`), as it did, blade by blade. Of the park it draws the tubes as galvanized
steel and the balls in the file's colours; the small boxes that make a turned panel solid are not drawn (the file draws
the panel as one box). Of the RoboMaster Battlefield it draws the blocks, the wall, the fence and the outposts in the
file's own colours; the clear panels of its fence, invisible solids in the file, are left out. The pictures of the
arenas in [`../media`](../media) are single frames of
`orbit.py`:

```bash
G=records/cerebellums_fixed_rules_kabaddi/g13_rules-on-walls-clean-s4_vs_rules-on-moves-robust-s2_seed2
python render/export_scene.py --states $G.npz --decisions $G.decisions.jsonl --result $G.result.json \
    --model records/cerebellums_fixed_rules_kabaddi/wct.mjb --out scene_kabaddi --g1 path/to/g1.xml
blender -b --factory-startup --python render/orbit.py -- --scene scene_kabaddi --out out --state 567 --count 1 \
    --from=-125 --to=-125 --radius 15 --height 6.5 --focal 24 --target=0,0,0.5 --size 3840x2160 --samples 256 --fonts FONTS
```

`--no-truss` hides the lighting truss from a camera that stands above it, as the wide picture of the kho-kho field
needs.
