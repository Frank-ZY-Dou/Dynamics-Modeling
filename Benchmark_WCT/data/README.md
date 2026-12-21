# data: what the driver knows about each policy

| folder | for |
|---|---|
| `wct_moves_robust_s2/` | the policy of [`../policy`](../policy), which played match 1 |
| `released_policy/` | Super Visual Mimic's own policy (`--policy released`) |

`moves.json` (from `humanoid/moves.py`) holds every trial of getting onto, over and off each platform from many
run-ups, and `routes`, the summary a planner uses. `doors.json` (from `humanoid/doors.py`) holds the crossings the driver
itself made from anywhere, 24 trials each; a game uses only those with at least 90 % success and at most 5 % falls.
`game_rules_vs_rules_*.json` are 64 games of the fixed rules on both sides, without and with walls: the baseline on the
same seeds.
