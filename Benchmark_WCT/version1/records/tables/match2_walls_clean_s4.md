48 games: 31 evaded, 16 tag, 1 chaser fell

| player | as chaser: tags | median tag s | closest m (median) | as evader: not tagged | closest m (median) | own falls | invalid answers | starts tried again | s per answer |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 4/15 (11–52 %) | 20.9 | 0.8 | 10/16 (39–82 %) | 2.0 | 1 | 0 | 0 | 3.8 |
| sonnet | 5/16 (14–56 %) | 19.1 | 1.7 | 11/16 (44–86 %) | 1.9 | 0 | 0 | 0 | 2.9 |
| opus | 7/16 (23–67 %) | 29.3 | 1.7 | 10/15 (42–85 %) | 0.8 | 0 | 1 | 3 | 5.6 |

| pair (same seeds) | seeds | A tags B | B tags A | only A | only B | sign test p | closest m: A chasing / B chasing |
|---|---|---|---|---|---|---|---|
| A = haiku, B = sonnet | 8 | 2 | 2 | 1 | 1 | 1.00 | 1.4 / 2.1 |
| A = haiku, B = opus | 8 | 2 | 4 | 2 | 4 | 0.69 | 0.7 / 0.9 |
| A = sonnet, B = opus | 8 | 3 | 3 | 2 | 2 | 1.00 | 0.8 / 2.5 |

Do the players differ in wins (tags as chaser and escapes as evader)? haiku 14, sonnet 16, opus 17 over 8 complete seeds; exact test p = 0.884
Do the players differ in tags as chaser? haiku 4, sonnet 5, opus 7 over 8 complete seeds; exact test p = 0.630
Do the players differ in escapes as evader? haiku 10, sonnet 11, opus 10 over 8 complete seeds; exact test p = 1.000

Fixed rules on both sides, the same seeds: 5 tags in 8: 0: evaded 30.0 s, 1: tag 20.7 s, 2: tag 19.3 s, 3: evaded 30.0 s, 4: tag 29.4 s, 5: tag 19.9 s, 6: evaded 30.0 s, 7: tag 14.6 s
Tags by seed, all pairings of the models: 0: 2/6, 1: 2/6, 2: 1/6, 3: 1/6, 4: 4/6, 5: 2/6, 6: 1/6, 7: 3/6

| model | answers | output tokens per answer (thinking) |
|---|---|---|
| claude-haiku-5-5 at medium | 1846 | 425 (408) |
| claude-opus-5-5 at medium | 1773 | 461 (445) |
| claude-sonnet-5-5 at medium | 1790 | 120 (103) |
