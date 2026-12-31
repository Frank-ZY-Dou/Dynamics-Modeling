32 games: 18 tag, 13 evaded, 1 evader fell

| player | margin | caught, as chaser | average chase time | escaped, as evader | average time free | own falls | ran off | invalid answers | tokens an answer | seconds it computed |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-2b-sft | +18.9 s | 16 of 16 | 10.3 s | 13 of 16 | 29.2 s | 1 | 0 | 0 of 1277 | – | – |
| search | −18.9 s | 3 of 16 | 29.2 s | 0 of 16 | 10.3 s | 0 | 0 | 0 of 1277 | – | – |

| pair, the better one first | starts | free longer by | 95 of 100 | p | escaped, the first | escaped, the other |
|---|---|---|---|---|---|---|
| qwen35-2b-sft, search | 16 | +18.9 s | +16.2 to +21.4 s | < 0.001 | 13 of 16 | 0 of 16 |

Margin: average time free less average chase time.  Free longer by: how much longer one stayed free from the other than the other from it, start by start; p: how often as large a difference comes from chance alone; 95 of 100: its range if the starts were drawn again (docs/SCORING.md).
