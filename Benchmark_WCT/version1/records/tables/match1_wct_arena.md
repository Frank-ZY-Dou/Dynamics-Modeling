48 games: 33 evaded, 14 tag, 1 chaser fell

| player | as chaser: tags | median tag s | closest m (median) | as evader: not tagged | closest m (median) | own falls | invalid answers | starts tried again | s per answer |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 7/15 (25–70 %) | 22.7 | 0.8 | 13/16 (57–93 %) | 2.6 | 1 | 0 | 18 | 4.5 |
| sonnet | 2/16 (3–36 %) | 24.4 | 3.0 | 7/15 (25–70 %) | 1.0 | 0 | 0 | 23 | 2.9 |
| opus | 5/16 (14–56 %) | 22.3 | 1.5 | 13/16 (57–93 %) | 1.5 | 0 | 0 | 13 | 5.5 |

| pair (same seeds) | seeds | A tags B | B tags A | only A | only B | sign test p | closest m: A chasing / B chasing |
|---|---|---|---|---|---|---|---|
| A = haiku, B = sonnet | 8 | 5 | 1 | 5 | 1 | 0.22 | 1.0 / 3.2 |
| A = haiku, B = opus | 8 | 2 | 2 | 1 | 1 | 1.00 | 1.5 / 1.7 |
| A = sonnet, B = opus | 8 | 1 | 3 | 0 | 2 | 0.50 | 1.8 / 1.3 |

Do the players differ in wins (tags as chaser and escapes as evader)? haiku 20, sonnet 9, opus 18 over 8 complete seeds; exact test p = 0.026
Do the players differ in tags as chaser? haiku 7, sonnet 2, opus 5 over 8 complete seeds; exact test p = 0.263
Do the players differ in escapes as evader? haiku 13, sonnet 7, opus 13 over 8 complete seeds; exact test p = 0.005

Fixed rules on both sides, the same seeds: 2 tags in 8: 0: tag 14.0 s, 1: evaded 30.0 s, 2: evaded 30.0 s, 3: evaded 30.0 s, 4: evaded 30.0 s, 5: tag 21.1 s, 6: evaded 30.0 s, 7: evaded 30.0 s
Tags by seed, all pairings of the models: 0: 2/6, 1: 0/6, 2: 2/6, 3: 0/6, 4: 1/6, 5: 4/6, 6: 4/6, 7: 1/6

| model | answers | output tokens per answer (thinking) |
|---|---|---|
| claude-haiku-5-5 at medium | 1823 | 427 (410) |
| claude-opus-5-5 at medium | 1801 | 434 (417) |
| claude-sonnet-5-5 at medium | 1786 | 141 (124) |
