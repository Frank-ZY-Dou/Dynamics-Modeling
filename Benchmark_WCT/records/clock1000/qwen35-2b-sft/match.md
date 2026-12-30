32 games: 20 tag, 11 evaded, 1 chaser out

| player | margin | caught, as chaser | average chase time | escaped, as evader | average time free | own falls | ran off | invalid answers | tokens an answer | seconds it computed |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-2b-sft | +20.8 s | 16 of 16 | 8.2 s | 12 of 16 | 29.0 s | 0 | 0 | 0 of 1157 | 14 | – |
| rules | −20.8 s | 4 of 16 | 29.0 s | 0 of 16 | 8.2 s | 0 | 1 | 0 of 1157 | 0 | – |

| pair, the better one first | starts | free longer by | 95 of 100 | p | escaped, the first | escaped, the other |
|---|---|---|---|---|---|---|
| qwen35-2b-sft, rules | 16 | +20.8 s | +18.3 to +22.8 s | < 0.001 | 12 of 16 | 0 of 16 |

Margin: average time free less average chase time.  Free longer by: how much longer one stayed free from the other than the other from it, start by start; p: how often as large a difference comes from chance alone; 95 of 100: its range if the starts were drawn again (docs/SCORING.md).
