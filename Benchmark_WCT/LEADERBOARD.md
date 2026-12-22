# Leaderboard

Benchmark_WCT has two layers, and every entry names both.

| | what it is | what it does | examples |
|---|---|---|---|
| **Brain** | the high-level controller | reads where both robots are every 0.5 s and answers where its robot should go | a language model, an agent, any program |
| **Cerebellum** | the low-level controller | turns "go there" into 29 joint targets at 50 Hz, and brings the crossings its driver has proven | [`policy/`](policy), Super Visual Mimic's released policy |

A brain is compared with other brains on the same cerebellum and in the same track: a track says what a brain is given.
A cerebellum is measured under the same reference brain. Both kinds of entry are welcome as pull requests: see
[Enter a brain](#enter-a-brain) and [Enter a cerebellum](#enter-a-cerebellum).

<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->

## Tracks

A track is what a brain is given. Entries of different tracks are not compared.

| track | what the brain is given | status |
|---|---|---|
| **Global information** | where both robots are (position, heading, speed, footing), the map of the arena, the planned ways | open |
| **Onboard RGB camera** | only the picture from the robot's own camera: no positions, no map | open |

## Brains

Matches between brains on one cerebellum. Ranks hold within a match: the numbers depend on who played.

### Match 1: track Global information, cerebellum `wct_moves_robust_s2`

Round robin, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-21; 48 games. Records: [`records/match1_wct_arena`](records/match1_wct_arena).

| rank | brain (high-level controller) | settings | wins | tags as chaser | not tagged as evader | own falls | invalid answers |
|---|---|---|---|---|---|---|---|
| 1 | **Claude Haiku 5.5** | medium effort, no tools, one model call per answer | 20 of 31 | 7 of 15 | 13 of 16 | 1 | 0 |
| 2 | **Claude Opus 5.5** | medium effort, no tools, one model call per answer | 18 of 32 | 5 of 16 | 13 of 16 | 0 | 0 |
| 3 | **Claude Sonnet 5.5** | medium effort, no tools, one model call per answer | 9 of 31 | 2 of 16 | 7 of 15 | 0 | 0 |

### Reference match against the fixed rules: track Global information

Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, 30 s (`--match BRAIN,rules --seeds 8`, 16 games). The same opponent and the same seeds for everyone.

| brain (high-level controller) | cerebellum (low-level controller) | settings | tags as chaser, of 8 | not tagged as evader, of 8 | own falls | records |
|---|---|---|---|---|---|---|
| Fixed rules (the reference brain) against itself | `wct_moves_robust_s2` | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 2 of 8 | 6 of 8 | 0 | [`data/wct_moves_robust_s2`](data/wct_moves_robust_s2) |
| Fixed rules (the reference brain) against itself | Super Visual Mimic, released policy | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 2 of 2 | 0 of 2 | 6 | [`data/released_policy`](data/released_policy) |

### Reference match against the fixed rules: track Onboard RGB camera

Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, 30 s (`--match BRAIN,rules --seeds 8 --track rgb`, 16 games). The same opponent and the same seeds for everyone. The opponent knows where both robots are, as in the other track; the brain does not.

| brain (high-level controller) | cerebellum (low-level controller) | settings | tags as chaser, of 8 | not tagged as evader, of 8 | own falls | records |
|---|---|---|---|---|---|---|
| **Seeker (the camera track's reference brain)** | `wct_moves_robust_s2` | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) | 0 of 8 | 1 of 8 | 0 | [`records/rgb_seeker_vs_rules`](records/rgb_seeker_vs_rules) |

## Cerebellums

The reference brain on both sides, the chaser on the Starter Plate, 30 s, 64 games without the boundary walls and 64 with them. Tags and falls of 64: a cerebellum that falls decides games that the brains should decide.

| cerebellum (low-level controller) | what | no walls: tags / falls | with walls: tags / falls | crossings proven | weights |
|---|---|---|---|---|---|
| **`wct_moves_robust_s2`** | Super Visual Mimic's network retrained for this arena, with turns on the spot ([model card](policy/MODEL_CARD.md)) | 26 / 0 of 64 | 31 / 1 of 64 | 3 of 23 | [`policy/`](policy) |
| **Super Visual Mimic, released policy** | as its authors released it; `--policy released` | 19 / 11 of 64 | 7 / 50 of 64 | 0 of 21 | fetched by `humanoid/fetch_svm.py` |

<!-- end of tables -->

A win is a tag as chaser or an escape as evader. A game that ends in a fall counts for neither side and is left out of
both totals. The full tables of a match, with intervals and tests, come from
[`benchmark/analyse.py`](benchmark/analyse.py).

## Enter a brain

1. Make your brain a player program: it reads one JSON line per turn and writes one back
   ([`benchmark/README.md`](benchmark/README.md)). [`examples/command_player.py`](examples/command_player.py) is a
   complete one without a model; [`benchmark/seeker.py`](benchmark/seeker.py) is one for the onboard RGB camera track.
2. Play the reference match, 16 games against the fixed rules:

   ```bash
   python benchmark/play.py --match NAME,rules --player "NAME=command:python my_brain.py" --seeds 8 --out records/NAME_vs_rules
   ```

   For the onboard RGB camera track add `--track rgb`: the brain then gets pictures in place of positions.

3. If you can run other brains too, play them a round robin the same way (`--match NAME,OTHER,...`) into another folder
   of `records/`.
4. Add your brain to `brains` in [`leaderboard.json`](leaderboard.json) and your folders to `reference` (and `matches`),
   then run `python benchmark/leaderboard.py`.
5. Open a pull request with the records, `leaderboard.json` and the rewritten `LEADERBOARD.md`. Say exactly what
   answered: model and version, effort or sampling settings, tools, and anything it was given beyond the benchmark's
   own system text and turns.

What gets checked: `python benchmark/play.py --replay records/NAME_vs_rules --out runs/verify` must replay every game
exactly. That proves the recorded answers give the recorded games on the stated cerebellum. It cannot prove what
produced the answers, so the description in step 5 matters.

## Enter a cerebellum

1. Export a policy for the same robot, camera and command set as [`policy/`](policy): `policy.onnx` and `meta.json`, as
   Super Visual Mimic's exporter writes them.
   It must turn on the spot (commands 12 and 13), as `policy/` does: the driver relies on it.
2. Measure its moves and the crossings its driver can prove, then play the reference games, 64 without walls and 64
   with them:

   ```bash
   python humanoid/moves.py --out runs/NAME --policy DIR --seeds 4 --workers 16
   python humanoid/doors.py --moves runs/NAME/moves.json --out runs/NAME --policy DIR --spot-turns --workers 16
   python humanoid/game.py --moves runs/NAME/moves.json --doors runs/NAME/doors.json --out runs/NAME --policy DIR --spot-turns --chases 64 --workers 16
   python humanoid/game.py --moves runs/NAME/moves.json --doors runs/NAME/doors.json --out runs/NAME --policy DIR --spot-turns --chases 64 --workers 16 --arena arena/wct_quad_walls.xml
   ```

3. Copy `moves.json`, `doors.json` and the two `game_rules_vs_rules_*.json` from `runs/NAME/` to `data/NAME/`, add the
   cerebellum to [`leaderboard.json`](leaderboard.json) and run `python benchmark/leaderboard.py`.
4. Open a pull request. Add the weights if you may share them, or say where they are; a cerebellum whose weights
   nobody can get is listed as such.

Brains can then be played on it: `python benchmark/play.py --policy DIR --moves data/NAME/moves.json --doors data/NAME/doors.json ...`.

## Rules for entries

- The arena with its boundary walls, the chaser on the Starter Plate, 30 s, an answer every 0.5 s, seeds 0 to 7.
- A brain sees only what its track gives it. It may take as long as it likes: the simulation waits.
- Nothing is tuned on the seeds it is scored on.
- An entry stays only as long as its records replay.
