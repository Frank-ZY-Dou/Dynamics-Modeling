32 games: 19 tag, 12 evaded, 1 chaser out

| player | margin | caught, as chaser | average chase time | escaped, as evader | average time free | own falls | ran off | invalid answers | tokens an answer | seconds it computed |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-2b-sft | +10.5 s | 16 of 16 | 17.1 s | 13 of 16 | 27.6 s | 0 | 0 | 0 of 1398 | – | – |
| opus56 | −10.5 s | 3 of 16 | 27.6 s | 0 of 16 | 17.1 s | 0 | 1 | 0 of 1398 | – | – |

| pair, the better one first | starts | free longer by | 95 of 100 | p | escaped, the first | escaped, the other |
|---|---|---|---|---|---|---|
| qwen35-2b-sft, opus56 | 16 | +10.5 s | +8.5 to +12.1 s | < 0.001 | 13 of 16 | 0 of 16 |

Margin: average time free less average chase time.  Free longer by: how much longer one stayed free from the other than the other from it, start by start; p: how often as large a difference comes from chance alone; 95 of 100: its range if the starts were drawn again (docs/SCORING.md).
