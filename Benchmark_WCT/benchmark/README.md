# benchmark: players, matches, replays and tables

| file | contents |
|---|---|
| `play.py` | games and round robins between competitors, each a brain under a low-level controller (`BRAIN@CEREBELLUM`), and replays of recorded games with a check of every state |
| `players.py` | players without a model service: the recorded replies of a game, and a program of your own |
| `brief.py` | what a language model is told: the rules, the map, and every field of the observation explained |
| `analyse.py` | the tables of a match: each player in both roles, each pair on the same seeds, exact permutation and sign tests, Wilson intervals |
| `film.py` | a film of a recorded game on the CPU |
| `rgb.py` | the onboard RGB camera track: a brain that gets only the picture from its robot's own camera |
| `seeker.py` | a brain for that track without a model, also as a player program |
| `leaderboard.py` | writes the tables of [`../LEADERBOARD.md`](../LEADERBOARD.md) from the records and `leaderboard.json` |

## Both layers in one command

Every competitor of `--match` is a brain under a cerebellum, written `BRAIN@CEREBELLUM`; without `@` it runs under the
default cerebellum (`--policy`, by default `moves-robust-s2`, the policy of `policy/`).

```bash
python benchmark/play.py --match mine,rules --player "mine=command:python my_brain.py" --seeds 8 --out runs/a   # two brains, one cerebellum
python benchmark/play.py --match rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out runs/b                # one brain, two cerebellums
python benchmark/play.py --match mine@walls-clean-s4,rules@walls-clean-s4 --player "mine=command:python my_brain.py" --seeds 8 --out runs/c
```

The names after `@` are those of `cerebellums` in [`../leaderboard.json`](../leaderboard.json) (the field `play`):
`moves-robust-s2`, `walls-clean-s4` and `released`. `--cerebellum NAME=POLICY_DIR,MOVES.json,DOORS.json` adds one of
your own for a run. In a game each robot is driven by its own policy, and its driver climbs only the crossings proven
for that policy; a brain is given the map of its own robot. A competitor with `@` is recorded as
`BRAIN-on-CEREBELLUM`, and every `.result.json` names, under `brain` and `cerebellum`, what each robot ran: the policy,
its `moves.json` and `doors.json`, and whether it turns on the spot. A replay takes the cerebellums from there.

`--arena` chooses the arena: `quad12` (the default: World Chase Tag's 12 m arena, version 4), `quad8` (its 8 m arena),
`wct2021` (its garden arena of 2021), `wct2017` and `wct2016` (its arenas of 2017 and 2016), `kabaddi`, `khokho` or
`parkour`, each a
real place in its real measures ([`../arena/README.md`](../arena/README.md)). A cerebellum plays in an arena with what was
measured of it there. `quad` is version 3 of the 12 m arena, superseded and kept for the games recorded in it. The
rules a brain is given say which arena it is in, how large it is and where the chaser starts; in version 3 they are
word for word those of matches 1 and 2. The onboard RGB camera track is played in the 12 m arena only, so far.

A match ranks a layer only if the other one is the same for everyone: the tables of `analyse.py` compare competitors
whatever they are, and it is the reader who must know which layer differed.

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

A reply comes back to the brain in `messages` as it was written, so keep it to the one JSON object. In match 2 a model
once wrote its reasoning into a visible reply; the next prompts carried that text, and the safety classifier of the
model's API refused some of them ([`../records/README.md`](../records/README.md)). A request that a model's service
refuses is that brain's missing answer: return any reply without a JSON object, and the turn counts as invalid.

In matches 1 and 2, every reply was one run of the Claude Code command-line client in a sandbox, at medium effort and
with no tools: `system` as its system prompt and `input` as its one message. A model that is called the same way gets
exactly what the models of those matches got.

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
