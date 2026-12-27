# data: what the driver knows about each cerebellum

| folder | for | its name in `play.py` |
|---|---|---|
| `wct_moves_robust_s2/` | the policy of [`../policy`](../policy), which played match 1 | `moves-robust-s2` (the default) |
| `wct_walls_clean_s4/` | the policy of [`../policies/wct_walls_clean_s4`](../policies/wct_walls_clean_s4), which played match 2 | `walls-clean-s4` |
| `released_policy/` | Super Visual Mimic's own policy | `released` |
| `wct_platforms/` | the policy of [`../policies/wct_platforms`](../policies/wct_platforms), measured in World Chase Tag's eight arenas | `platforms` |

The files directly in a folder are the measurements in version 3 of the 12 m WCT Quad (`--arena quad`), in which
matches 1 and 2 were played. Below each folder, `quad12/` holds the same four files for version 4, where a game is
played now, and `quad8/`, `wct2026/`, `wct2021/`, `wct2017/`, `wct2016/`, `meetup13/`, `wct2015/`, `kabaddi/`, `khokho/`, `parkour/` and `rmua2022/` those
measured in the 8 m Quad, in the arenas of 2026, 2021, 2017, 2016 (two) and 2015, on the kabaddi court, on the kho-kho field, in the parkour
park and on the RoboMaster 2022 Battlefield (`play.py --arena kabaddi` takes them from there).
On the courts, in the park and on the Battlefield there is no board to cross, so their `doors.json` is empty; in the 8 m
Quad it holds the trials, of which none was sure enough to be used; in the arena of 2017 three and two of them are, for
the two trained cerebellums; in that of 2016 five and one; in that of 2021 one and none.

`moves.json` (from `humanoid/moves.py`) holds every trial of getting onto, over and off each platform from many
run-ups, and `routes`, the summary a planner uses. `doors.json` (from `humanoid/doors.py`) holds the crossings the driver
itself made from anywhere, 24 trials each; a game uses only those with at least 90 % success and at most 5 % falls.
`game_rules_vs_rules_*.json` are 64 games of the fixed rules on both sides, both robots under this cerebellum, without
and with walls: the baseline on the same seeds, and the cerebellum's own line on the leaderboard.

`wct_platforms/` also holds `crossings.json` and `crossings_reference.json`, 200 trials on each of 23 platform sides of the 12 m Quad for that
policy and for `moves-robust-s2`; `crossings_<name>.json`, the same for five other cerebellums; and `chases.json` and `chases_reference.json`, 540 games of the fixed rules under each from other starts
([`training/evaluate_crossings.py`](../training/evaluate_crossings.py)).

## Blacklist Flight Club, 2018

Each of the seven controllers has a `flight2018/` folder with 80 trials onto a platform,
80 over and 40 down. Across the five approaches, four controllers produced ten crossing
candidates between them. In 24 trials per candidate, the best result was 12 crossings
and 10 falls with `walls-clean-s4`. None met the thresholds above, so the driver plans
around the platforms.

These single-robot trials ran on Intel Xeon Platinum 8480C processors with AVX-512.
The folders contain no game records. Games for submission require a machine
[without AVX-512](../CONTRIBUTING.md).
