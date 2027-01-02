# data: what the driver knows about each cerebellum

| folder | for | its name in `play.py` |
|---|---|---|
| `wct_moves_robust_s2/` | the policy of [`../policy`](../policy), on which brains are examined | `moves-robust-s2` (the default) |
| `wct_walls_clean_s4/` | the policy of [`../policies/wct_walls_clean_s4`](../policies/wct_walls_clean_s4) | `walls-clean-s4` |
| `wct_platforms/`, `wct_platforms_getup/`, `wct_platforms_sprint/` | the policies of [`../policies/wct_platforms`](../policies/wct_platforms), [`../policies/wct_platforms_getup`](../policies/wct_platforms_getup) and [`../policies/wct_platforms_sprint`](../policies/wct_platforms_sprint) | `platforms`, `platforms-getup`, `platforms-sprint` |
| `heuristic_program/` | the program of [`../policies/heuristic_program`](../policies/heuristic_program) | `heuristic-program` |
| `released_policy/` | Super Visual Mimic's own policy | `released` |
| `groot_decoupled/`, `sonic/`, `holosoma_fastsac/`, `php_student/` | the policies of [`../policies`](../policies) of the same names | `groot-decoupled`, `sonic`, `holosoma-fastsac`, `php-student` |

- `motion.json` (from [`humanoid/motion.py`](../humanoid/motion.py)): how the robot answers its commands, fitted to 85 minutes of walking, running, turning and stopping on an empty floor; how far it goes on when it is told to stand
  (`stands_after`); and how far the forecast can be trusted (`off`, `stops`). Then, from [`humanoid/course.py`](../humanoid/course.py), how much room the driver keeps to structures with this controller (`room`, by the arena's file: metres, and seconds for which the
  robot may go on as it goes and still keep them), and the chases against the reference in which that was tried, arena by arena (`course`). And from [`humanoid/ground.py`](../humanoid/ground.py), for
  [arenas whose ground goes up and down](../docs/ARENAS.md#arenas-whose-ground-goes-up-and-down), how high a ledge the controller climbs and drops off (`ledges`, with what was done of the 24 trials at each height, on stairs, ramps and through gates too) and
  the lowest and the highest roof under which it crawls (`crawl`). In those arenas no crossing is measured beforehand, which is what `no_crossings.json` says: the driver finds the ledges on the map.
- `<arena>/moves.json` (from [`humanoid/moves.py`](../humanoid/moves.py)): every trial of getting onto, over and off each platform from many run-ups, and `routes`, the summary a planner uses.
- `<arena>/doors.json` (from [`humanoid/doors.py`](../humanoid/doors.py)): the crossings that the driver itself made from anywhere. `tried`: every candidate, 24 trials of those that could still be good enough after eight; `doors`: for every side the quickest that was good enough, with 24 new
  trials, or else the best of those that were not. A game uses only those with at least 90 % success and at most 5 % falls or robots that ran off.

- `heuristic_program/tests/league_plays.json`: the league games of an earlier version of this program, and of this one before its ledges were measured. They do not count; they are here so that every play is.
- `wct_platforms_sprint/tests/`: every trial of the tests of this policy and of `wct_platforms_getup` on the same seeds (`*_getup.json`): crossings and getting up as in
  [`../version1/data`](../version1/data), the runs on open floor, the changes of command and the pushes of [`training/evaluate_sprint.py`](../training/evaluate_sprint.py).

On the courts, in the park and on the Battlefield there is no board to cross. What was measured for version 1 of the game is in [`../version1/data`](../version1/data).
