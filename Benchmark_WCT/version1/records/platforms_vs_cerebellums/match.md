48 games: 24 tag, 23 evaded, 1 evader fell

| player | as chaser: tags | median tag s | closest m (median) | as evader: not tagged | closest m (median) | own falls | invalid answers | starts tried again | s per answer |
|---|---|---|---|---|---|---|---|---|---|
| rules-on-moves-robust-s2 | 9/16 (33–77 %) | 28.2 | 0.7 | 7/15 (25–70 %) | 0.7 | 1 | 0 | 0 | – |
| rules-on-platforms | 7/15 (25–70 %) | 17.1 | 0.6 | 8/16 (28–72 %) | 0.7 | 0 | 0 | 0 | – |
| rules-on-walls-clean-s4 | 8/16 (28–72 %) | 13.6 | 0.7 | 8/16 (28–72 %) | 0.7 | 0 | 0 | 0 | – |

| pair (same seeds) | seeds | A tags B | B tags A | only A | only B | sign test p | closest m: A chasing / B chasing |
|---|---|---|---|---|---|---|---|
| A = rules-on-moves-robust-s2, B = rules-on-platforms | 8 | 4 | 4 | 1 | 1 | 1.00 | 0.7 / 0.7 |
| A = rules-on-moves-robust-s2, B = rules-on-walls-clean-s4 | 8 | 5 | 4 | 2 | 1 | 1.00 | 0.7 / 0.7 |
| A = rules-on-platforms, B = rules-on-walls-clean-s4 | 8 | 3 | 4 | 1 | 2 | 1.00 | 0.6 / 0.8 |

Do the players differ in wins (tags as chaser and escapes as evader)? rules-on-moves-robust-s2 16, rules-on-platforms 15, rules-on-walls-clean-s4 16 over 8 complete seeds; exact test p = 1.000
Do the players differ in tags as chaser? rules-on-moves-robust-s2 9, rules-on-platforms 7, rules-on-walls-clean-s4 8 over 8 complete seeds; exact test p = 0.909
Do the players differ in escapes as evader? rules-on-moves-robust-s2 7, rules-on-platforms 8, rules-on-walls-clean-s4 8 over 8 complete seeds; exact test p = 1.000

| model | answers | output tokens per answer (thinking) |
|---|---|---|
