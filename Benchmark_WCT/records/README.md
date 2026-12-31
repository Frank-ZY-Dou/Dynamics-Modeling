# records: the recorded games

| folder | what | games |
|---|---|---|
| `exam/<BRAIN>/` | the exam of a brain in a world that waits, `play.py --exam BRAIN` | 32 |
| `clock1000/<BRAIN>/` | the exam on [the thinking clock](../docs/SCORING.md#the-thinking-clock), 1,000 tokens a second | 32 |
| `rgb/<BRAIN>/` | the exam in [the onboard camera track](../benchmark/README.md#the-onboard-rgb-camera-track), of a brain that took the exam above, too; the Seeker's is in `exam/seeker/` | 32 |
| `pairs/<A>_vs_<B>/` | two brains against each other | 16 or more |
| `league/<ARENA>.json` | the league of the cerebellums, `benchmark/league.py`: outcomes only, one line a game; every game can be played again | 1,440 an arena |
| `league_towns/<ARENA>.json` | the same league in [arenas without a flat way](../docs/ARENAS.md#arenas-whose-ground-goes-up-and-down), `map_101` to `map_112` | 1,440 an arena |

What was played in version 1 of the game is in [`../version1/records`](../version1/records).

For every game `gNN_<chaser>_vs_<evader>_seed<S>`:

| file | contents |
|---|---|
| `.result.json` | the outcome, the time, whether an arm made the touch, when a robot first stepped over the line, invalid answers, the brain and the cerebellum of each robot, the draw of the lottery that its starts come from, and after how many replies a game was cut, if it was |
| `.decisions.jsonl` | every observation and every answer, with the reply as it was written, the fingerprint of the question as the brain got it (`asked`, the first 16 digits of its SHA-256), on the clock its tokens and processor seconds, and the control step from which it counted |
| `.npz` | the states of both robots at 25 Hz (`qpos`), the last moment included |
| `.calls.jsonl` | for a language model: every call, with model, settings, seconds, tokens, and what became of a call that failed |

`wct.mjb` is the MuJoCo model that the games of a folder were played in, for films; `match.md` its tables.

```bash
python benchmark/play.py --replay records/exam/search --out runs/replay --workers 16      # a match again, every state compared
python benchmark/league.py --check records/league --sample 60                              # a sample of the league again
python benchmark/league.py --check records/league_towns --sample 60                        # and of the one in the towns
```
