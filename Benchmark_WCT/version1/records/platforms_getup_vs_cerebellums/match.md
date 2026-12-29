48 games: 27 evaded, 21 tag

| player | as chaser: tags | median tag s | closest m (median) | as evader: not tagged | closest m (median) | own falls | invalid answers | starts tried again | s per answer |
|---|---|---|---|---|---|---|---|---|---|
| rules-on-moves-robust-s2 | 11/16 (44–86 %) | 24.2 | 0.7 | 11/16 (44–86 %) | 0.7 | 0 | 0 | 0 | – |
| rules-on-platforms-getup | 4/16 (10–49 %) | 21.1 | 0.6 | 8/16 (28–72 %) | 0.8 | 0 | 0 | 0 | – |
| rules-on-walls-clean-s4 | 6/16 (18–61 %) | 18.4 | 0.7 | 8/16 (28–72 %) | 0.7 | 0 | 0 | 0 | – |

| pair (same seeds) | seeds | A tags B | B tags A | only A | only B | sign test p | closest m: A chasing / B chasing |
|---|---|---|---|---|---|---|---|
| A = rules-on-moves-robust-s2, B = rules-on-platforms-getup | 8 | 6 | 1 | 5 | 0 | 0.06 | 0.6 / 0.6 |
| A = rules-on-moves-robust-s2, B = rules-on-walls-clean-s4 | 8 | 5 | 4 | 2 | 1 | 1.00 | 0.7 / 0.7 |
| A = rules-on-platforms-getup, B = rules-on-walls-clean-s4 | 8 | 3 | 2 | 3 | 2 | 1.00 | 0.6 / 0.9 |

Do the players differ in wins (tags as chaser and escapes as evader)? rules-on-moves-robust-s2 22, rules-on-platforms-getup 12, rules-on-walls-clean-s4 14 over 8 complete seeds; exact test p = 0.082
Do the players differ in tags as chaser? rules-on-moves-robust-s2 11, rules-on-platforms-getup 4, rules-on-walls-clean-s4 6 over 8 complete seeds; exact test p = 0.008
Do the players differ in escapes as evader? rules-on-moves-robust-s2 11, rules-on-platforms-getup 8, rules-on-walls-clean-s4 8 over 8 complete seeds; exact test p = 0.685

| model | answers | output tokens per answer (thinking) |
|---|---|---|
