# benchmark: players, matches, replays and tables

| file | contents |
|---|---|
| `play.py` | games and round robins between players, and replays of recorded games with a check of every state |
| `players.py` | players without a model service: the recorded replies of a game, and a program of your own |
| `brief.py` | what a language model is told: the rules, the map, and every field of the observation explained |
| `analyse.py` | the tables of a match: each player in both roles, each pair on the same seeds, exact permutation and sign tests, Wilson intervals |
| `film.py` | a film of a recorded game on the CPU |
| `rgb.py` | the onboard RGB camera track: a brain that gets only the picture from its robot's own camera |
| `seeker.py` | a brain for that track without a model, also as a player program |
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

## The onboard RGB camera track

`--track rgb` gives a brain only the picture from its robot's own camera
([`../humanoid/camera.py`](../humanoid/camera.py)): 384 x 256 pixels, from the chest, looking ahead and 27 degrees
down, 85 degrees across, so the horizon lies along the top edge. The brain is not told where either robot is and gets
no map. A turn of the protocol above then carries the picture:

```json
{"role": "evader", "system": "You steer one humanoid robot ... You are not told where the robots are ...",
 "messages": [{"role": "user", "content": "{\"role\":\"evader\",\"time\":0.0,\"time_left\":30.0,\"speed\":0.0,\"last\":\"start\"}"}],
 "input": "Current observation: ...", "image": "<this turn's picture: a PNG in base64>"}
```

and the reply names a point in the robot's own frame, metres ahead of it and metres to its left:
`{"go": [1.5, -0.4]}`, `{"go": [1.5, -0.4], "gait": "walk"}` or `{"stand": true}`. From there on the game is the same:
the driver plans the way and the cerebellum moves the body. `messages` hold the earlier turns without their pictures; a
program that wants to remember pictures keeps them itself, since it runs for the whole game.

The picture is a plain colour rendering, not a photograph: the model's colours, one light, no cast shadows, the floor
in 1 m tiles. The chaser is red and the evader blue; a robot sees its own arms and legs. `--keep-pictures` writes every
picture a brain got to `OUT/pictures`. [`seeker.py`](seeker.py) is a complete brain for this track without a model:
it turns towards the other robot's colour, or away from it. A replay renders every picture again and compares it with
the recorded one.
