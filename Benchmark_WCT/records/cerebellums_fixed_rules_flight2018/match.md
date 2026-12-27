48 games: 15 evaded, 14 chaser fell, 12 tag, 7 evader fell

| player | as chaser: tags | median tag s | closest m (median) | as evader: not tagged | closest m (median) | own falls | invalid answers | starts tried again | s per answer |
|---|---|---|---|---|---|---|---|---|---|
| rules-on-moves-robust-s2 | 6/13 (23–71 %) | 12.9 | 1.0 | 7/8 (53–98 %) | 1.5 | 1 | 0 | 0 | – |
| rules-on-released | 0/2 (0–66 %) | – | 3.7 | 0/10 (0–28 %) | 0.5 | 20 | 0 | 0 | – |
| rules-on-walls-clean-s4 | 6/12 (25–75 %) | 15.4 | 0.6 | 8/9 (56–98 %) | 1.5 | 0 | 0 | 0 | – |

| pair (same seeds) | seeds | A tags B | B tags A | only A | only B | sign test p | closest m: A chasing / B chasing |
|---|---|---|---|---|---|---|---|
| A = rules-on-moves-robust-s2, B = rules-on-released | 8 | 5 | 0 | 5 | 0 | 0.06 | 0.5 / 4.3 |
| A = rules-on-moves-robust-s2, B = rules-on-walls-clean-s4 | 8 | 1 | 1 | 1 | 1 | 1.00 | 1.4 / 1.2 |
| A = rules-on-released, B = rules-on-walls-clean-s4 | 8 | 0 | 5 | 0 | 5 | 0.06 | 3.4 / 0.6 |

Do the players differ in wins (tags as chaser and escapes as evader)? rules-on-moves-robust-s2 13, rules-on-released 0, rules-on-walls-clean-s4 14 over 8 complete seeds; exact test p = 0.001
Do the players differ in tags as chaser? rules-on-moves-robust-s2 6, rules-on-released 0, rules-on-walls-clean-s4 6 over 8 complete seeds; exact test p = 0.031
Do the players differ in escapes as evader? rules-on-moves-robust-s2 7, rules-on-released 0, rules-on-walls-clean-s4 8 over 8 complete seeds; exact test p = 0.004

| model | answers | output tokens per answer (thinking) |
|---|---|---|
