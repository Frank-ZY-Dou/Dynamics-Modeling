# records: match 1

The 48 games of match 1 in the arena with walls: Haiku 5.5, Sonnet 5.5 and Opus 5.5 at medium effort, every pair both
ways on seeds 0 to 7, played seed by seed. For every game `gNN_<chaser>_vs_<evader>_seed<S>`:

| file | contents |
|---|---|
| `.result.json` | the outcome, the time, the closest approach, invalid answers, and each player's model, effort, answers, seconds and tokens |
| `.decisions.jsonl` | every decision: the observation, the model's raw reply, the answer read from it |
| `.calls.jsonl` | every call to a model: exit status, seconds, tokens, and what was done after a call that failed. A failed call was never taken for an answer; it was tried again |
| `.npz` | the states of both robots at 25 a second (`qpos`, float32) |

`rgb_seeker_vs_rules/` holds the reference match of the onboard RGB camera track's brain without a model
(`benchmark/seeker.py`) against the fixed rules: 16 games on seeds 0 to 7. A decision of the seeker has, under `shown`,
what it was given: time, speed, the fate of its last answer and the SHA-256 of the picture's pixels; `reply` is its
answer in the robot's own frame and `answer` the same as a point of the arena.

`wct.mjb` is the compiled MuJoCo model the games were played in (MuJoCo 3.16.0); it contains the Unitree G1 robot model
under Unitree's BSD 3-Clause licence ([`../LICENSES/BSD-3-Clause-Unitree.txt`](../LICENSES/BSD-3-Clause-Unitree.txt)).
`tables/match1_wct_arena.md` holds the tables of [`../benchmark/analyse.py`](../benchmark/analyse.py):

```bash
python benchmark/analyse.py records/match1_wct_arena --rules data/wct_moves_robust_s2/game_rules_vs_rules_plate_30s_wct_quad_walls.json
python benchmark/play.py --replay records/match1_wct_arena --out runs/replay       # every game again, checked state by state
python benchmark/film.py records/match1_wct_arena g34_sonnet_vs_opus_seed5          # a film of one game on the CPU
```
