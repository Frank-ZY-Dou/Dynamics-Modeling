# benchmark: players, matches, replays and tables

| file | contents |
|---|---|
| `play.py` | games and round robins between players, and replays of recorded games with a check of every state |
| `players.py` | players without a model service: the recorded replies of a game, and a program of your own |
| `brief.py` | what a language model is told: the rules, the map, and every field of the observation explained |
| `analyse.py` | the tables of a match: each player in both roles, each pair on the same seeds, exact permutation and sign tests, Wilson intervals |
| `film.py` | a film of a recorded game on the CPU |
| `leaderboard.py` | writes the tables of [`../LEADERBOARD.md`](../LEADERBOARD.md) from the records and `leaderboard.json` |

## The protocol of a player program

`--player NAME=command:CMD` starts `CMD` once per player and game. For every turn it gets one line on standard input:

```json
{"role": "chaser", "system": "You steer one humanoid robot in a game of chase tag ...",
 "messages": [{"role": "user", "content": "{\"role\":\"chaser\",\"time\":0.0, ...}"}],
 "input": "Current observation:\n{\"role\":\"chaser\",\"time\":0.0, ...}\n\nAnswer the current observation with one JSON object and nothing else.\n"}
```

and answers with one line on standard output:

```json
{"reply": "{\"go\": [-0.1, 0.1]}"}
```

`system` is the same for the whole game. `messages` holds the last six observations with the five replies between them,
the newest observation last; `input` is the same written as one text. The game reads the first JSON object in the reply:
`{"go": [x, y]}`, `{"go": [x, y], "gait": "walk"}` or `{"stand": true}`; anything else counts as standing and as an
invalid answer. The simulation waits for the reply.

In match 1, every reply was one run of the Claude Code command-line client in a sandbox, at medium effort and with no
tools: `system` as its system prompt and `input` as its one message. A model that is called the same way gets exactly
what the models of match 1 got.
