# When only a hand can tag

[Watch the 24-second film](https://frank-zy-dou.github.io/projects/RobotWCT/#film) · [Inspect a tag in 3D](https://frank-zy-dou.github.io/projects/RobotWCT/#levels) · [Read the trial records](../data/hand_tags/trials.csv)

The red G1 has 30 seconds to touch the blue G1 with a palm or finger. Open WCT 1 · 2016 and choose **View tag**. At 25.068 seconds, the middle link of the red robot's right index finger touches the blue robot's right hip. You can rotate the camera at that instant. In the Chainstore, the two bodies touch at 10.618 seconds and the chase continues. Blue escapes.

This study has a separate referee. The [V2 leaderboard](../LEADERBOARD.md) still uses the standard G1 and its original scoring rule.

## Reproduce a chase

Run these commands from `Benchmark_WCT` in the [benchmark environment](USAGE.md). The simulations used MuJoCo 3.16.0. Set up the usual G1 assets first. For the articulated condition, point `WUJI` at the [hand2/hand2_2 directory of wuji-description](https://github.com/wuji-technology/wuji-description/tree/ffeb47f18545e135abba4386ff745c940cb8ce28/hand2/hand2_2), including its MJCF and meshes. The optional runner reads the local files. No WUJI model files are bundled here. The [crawl controller](../policies/platforms_crawl/MODEL_CARD.md) also needs the separately supplied SONIC files.

```sh
export WUJI=/path/to/wuji-description/hand2/hand2_2
manifest="$PWD/data/hand_tags/hands.sha256"
(cd "$WUJI" && sha256sum -c "$manifest")

# The last shot of the film
python tools/wuji_tags.py --arena wct2016 --match rules,search --seed 7015 \
  --hand wuji --wuji "$WUJI" --trace --out runs/wct2016-tag

# A new course and two hands from the same start
python arena/generate.py 151
python tools/wuji_tags.py --arena map_151 --seed 87100 --match rules,search \
  --hand stock --out runs/151-stock
python tools/wuji_tags.py --arena map_151 --seed 87100 --match rules,search \
  --hand wuji --wuji "$WUJI" --out runs/151-wuji
```

`--match` gives the chaser first. Use a new output directory for each run. The default controller is `platforms`. Use `--body platforms-crawl` for the low passages in the study, and `--ms 1` for the finer time step. For the ordinary V2 rules on the new map, run `python benchmark/play.py --match search,rules --arena map_151 --policy platforms --seeds 2 --from-seed 87100 --out runs/151-v2`.

The [twelve replay configurations](../data/hand_tags/replays.csv) identify every arena, start and pair of players in the film. Each clip covers two seconds of a simulated chase. Six venues were reconstructed and six courses were generated. These selected examples are separate from the paired evaluation.

## What the simulator checks

- Both robots carry the same hand model. The stock condition uses the original hand spheres. In the WUJI condition we remove those spheres before compilation and attach Hand 2.2 on both wrists. The adapter origin is 41.5 mm along each wrist yaw link's local x axis, rotated by −90° about local y. This mounting convention is a simulation assumption.
- Each G1 has 29 controlled body joints and 40 additional actuated joints in the WUJI condition. Motors hold a relaxed target posture with the supplied force limits. Fingers move under contact. Neither brain commands a grasp. The original wrist inertia remains, so the added hand inertias increase model mass from 33.34 to 34.72 kg. These are model masses. A physical adapter and wrist assembly may differ.
- At each physics step, the chaser must pass the benchmark's upright check. We require an active contact constraint at zero or negative separation. The standard sphere, or a WUJI palm or finger, may touch any part of the opponent. On the chaser, the wrist adapter, forearm and torso cannot score. The WUJI body named `wrist` carries the palm mesh. The separate `mount` is excluded.
- `chase.json` records the first active inter-robot contact, the first legal tag and the outcome. The first-contact time gives an alternative stopping rule along the same motion. It does not reproduce the official leaderboard. Falls and exits retain the ordinary referee's timing. A fall is dated to the start of the down interval and the replay runs through confirmation.
- `--trace` also saves decisions and a state archive. Read `qpos[:, order]` from `chase.npz` for the two robots' joint states. Use `time` for sampling. A tag between regular ticks has its own terminal sample and the archived contact velocity and control inputs. The web player interpolates these states for display. MuJoCo decides the tag before rendering.

## Paired evaluation

The map generator selected the following 12 new courses by geometry before play. Six are terraced and six have low passages. The six reconstructed arenas are `quad12`, `wct2021`, `wct2017`, `wct2016`, `meetup13` and `wct2015`. Each arena has four starts (87100–87103), with fixed rules and Planner exchanging roles at each. Both robots use Platforms, with SONIC for crawling on the low courses. The same policy settings and starting positions are used across hand models. There is no retraining.

```sh
python arena/generate.py 151 152 153 154 155 156 241 242 243 351 352 353
sha256sum -c data/hand_tags/maps.sha256
python arena/generate.py --check
python tools/check_hand_tags.py
```

The last command needs only NumPy and the supplied CSV. It checks the pairings, reads outcomes and recomputes the intervals. The first two conditions give 18 arenas × 8 chases × 2 hand models × 2 time steps = **576 simulations**.

| Step | Hands | Any active touch | Hand tags | Escapes | Falls, red / blue | Exits, red / blue |
|---|---|---:|---:|---:|---:|---:|
| 2 ms | Stock | 98 | 95 | 15 | 13 / 12 | 5 / 4 |
| 2 ms | WUJI | 95 | 93 | 13 | 21 / 5 | 9 / 3 |
| 1 ms | Stock | 96 | 91 | 20 | 10 / 10 | 8 / 5 |
| 1 ms | WUJI | 94 | 87 | 19 | 22 / 7 | 5 / 4 |

Each row covers 144 chases. Any active touch includes hand tags. At 2 ms, 36 of 93 WUJI hand tags followed an earlier contact by another body part. Two additional contacts never led to a tag. The WUJI hand tagged in 21 pairs where the sphere did not, and the sphere alone tagged in 23.

WUJI minus stock was **−1.4 percentage points** at 2 ms (95% interval −11.1 to +9.7) and **−2.8 points** at 1 ms (−11.8 to +6.3). We resampled whole arenas with replacement within each of the three groups. Each draw kept all starts, role swaps and hand models together. We report percentiles of 20,000 draws. On just the 12 new maps the corresponding tag counts were 55 vs 56 and 47 vs 55. The intervals are wide, and changing the integration step changed the tag outcome in 44 of 144 games for each hand model.

### Why look separately at the terraces?

After seeing more falls on the six terrace maps, we repeated all 48 starts and role assignments there at both step sizes with a third configuration (`--hand proxy --wuji "$WUJI"`). This adds **96 exploratory simulations**. We kept the articulated hands' inertias, joints, motors and targets but disabled their collision meshes. The original hand spheres handled contact. The CSV includes these runs under `proxy`.

| Step | Chaser falls with stock hands | With added hand dynamics and sphere contacts | With WUJI contacts |
|---|---:|---:|---:|
| 2 ms | 8 / 48 | 12 / 48 | 18 / 48 |
| 1 ms | 6 / 48 | 12 / 48 | 18 / 48 |

The intermediate counts motivate separate tests of added mass, articulation and contact geometry. We selected this group after inspecting the data. The experiments cover these controllers in simulation. They do not measure a physical hand's grip strength or safe impact load. See the [separate load experiments](HARDWARE.md).
