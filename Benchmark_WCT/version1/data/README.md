# data: what the driver knows about each cerebellum

| folder | for | its name in `play.py` |
|---|---|---|
| `wct_moves_robust_s2/` | the policy of [`../policy`](../../policy), which played match 1 | `moves-robust-s2` (the default) |
| `wct_walls_clean_s4/` | the policy of [`../policies/wct_walls_clean_s4`](../../policies/wct_walls_clean_s4), which played match 2 | `walls-clean-s4` |
| `released_policy/` | Super Visual Mimic's own policy | `released` |
| `wct_platforms/` | the policy of [`../policies/wct_platforms`](../../policies/wct_platforms), measured in World Chase Tag's eight arenas | `platforms` |
| `wct_platforms_getup/` | the policy of [`../policies/wct_platforms_getup`](../../policies/wct_platforms_getup), measured in World Chase Tag's nine arenas | `platforms-getup` |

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

`wct_platforms_getup/` also holds the trials of three tests that this policy, `platforms` and `moves-robust-s2` took on the same seeds. For every test there are
three files: `<test>.json` for this policy, `<test>_platforms.json` and `<test>_reference.json` for the other two.

| file | what | script |
|---|---|---|
| `crossings` | 200 trials on each of 23 platform sides of the 12 m Quad, seeds 60000 to 60199 | [`evaluate_crossings.py`](../training/evaluate_crossings.py) |
| `getup` | getting up, from lying and after a push, 256 seeds each, 61000 to 61255 | [`evaluate_getup.py`](../training/evaluate_getup.py) |
| `line_present` | 256 games of the fixed rules with the present driver, seeds 62000 to 62255: every step over the boundary line | [`evaluate_line.py`](../training/evaluate_line.py) |
| `line_changed` | the same starts, with a driver that keeps its distance from the line. That driver is an experiment of this script and not part of the benchmark | the same |
