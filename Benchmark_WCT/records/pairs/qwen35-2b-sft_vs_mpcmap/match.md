32 games: 27 tag, 5 evaded

| player | margin | caught, as chaser | average chase time | escaped, as evader | average time free | own falls | ran off | invalid answers | tokens an answer | seconds it computed |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-2b-sft | +6.9 s | 16 of 16 | 15.6 s | 5 of 16 | 22.5 s | 0 | 0 | 0 of 1236 | – | – |
| mpcmap | −6.9 s | 11 of 16 | 22.5 s | 0 of 16 | 15.6 s | 0 | 0 | 0 of 1236 | – | – |

| pair, the better one first | starts | free longer by | 95 of 100 | p | escaped, the first | escaped, the other |
|---|---|---|---|---|---|---|
| qwen35-2b-sft, mpcmap | 16 | +6.9 s | +4.9 to +9.0 s | < 0.001 | 5 of 16 | 0 of 16 |

Margin: average time free less average chase time.  Free longer by: how much longer one stayed free from the other than the other from it, start by start; p: how often as large a difference comes from chance alone; 95 of 100: its range if the starts were drawn again (docs/SCORING.md).
