16 games: 8 evaded, 5 tag, 2 chaser fell, 1 evader fell

| player | as chaser: tags | median tag s | closest m (median) | as evader: not tagged | closest m (median) | own falls | invalid answers | starts tried again | s per answer |
|---|---|---|---|---|---|---|---|---|---|
| qwen38 | 2/7 (8–64 %) | 22.2 | 0.8 | 3/6 (19–81 %) | 0.8 | 0 | 16 | 0 | 72.7 |
| qwen4 | 3/6 (19–81 %) | 28.0 | 0.8 | 5/7 (36–92 %) | 0.8 | 3 | 15 | 0 | 7.7 |

| pair (same seeds) | seeds | A tags B | B tags A | only A | only B | sign test p | closest m: A chasing / B chasing |
|---|---|---|---|---|---|---|---|
| A = qwen38, B = qwen4 | 8 | 2 | 3 | 1 | 2 | 1.00 | 0.9 / 0.9 |

Do the players differ in wins (tags as chaser and escapes as evader)? qwen38 5, qwen4 8 over 8 complete seeds; exact test p = 0.500
Do the players differ in tags as chaser? qwen38 2, qwen4 3 over 8 complete seeds; exact test p = 1.000
Do the players differ in escapes as evader? qwen38 3, qwen4 5 over 8 complete seeds; exact test p = 0.500

Fixed rules on both sides, the same seeds: 6 tags in 8: 0: tag 13.2 s, 1: tag 13.5 s, 2: tag 14.2 s, 3: tag 29.3 s, 4: tag 28.8 s, 5: evaded 30.0 s, 6: evaded 30.0 s, 7: tag 14.9 s
Tags by seed, all pairings of the models: 0: 0/2, 1: 0/2, 2: 1/2, 3: 2/2, 4: 1/2, 5: 0/2, 6: 1/2, 7: 0/2

| model | answers | output tokens per answer (thinking) |
|---|---|---|
| Qwen3.8-27B at medium | 809 | 3513 (3498) |
| Qwen4-35B-A3B at low | 809 | 2157 (2142) |
