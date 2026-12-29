# benchmark: players, matches, replays and tables

| file | contents |
|---|---|
| `play.py` | games, matches and exams between competitors, each a brain under a low-level controller (`BRAIN@CEREBELLUM`), and replays of recorded games with a check of every state |
| `league.py` | the league of the cerebellums: everyone against everyone in every arena |
| `players.py` | players without a model service: the recorded replies of a game, our own players asked again, and a program of your own, whose replies are written down as they come |
| `brief.py` | what a language model is told: the rules, the map, and every field of the observation explained |
| `draw.py` | the draw of the starts that nobody can know: a round of a public lottery, asked and checked |
| `scoring.py` | how a chase is scored: an entrant's two abilities, the starts of an exam, the exact test, how firm a margin is, and whether a match is whole ([`../docs/SCORING.md`](../docs/SCORING.md)) |
| `analyse.py` | the tables of a match, `match.md` beside its games |
| `leaderboard.py` | writes the tables of [`../LEADERBOARD.md`](../LEADERBOARD.md) from the records and `leaderboard.json`, and says whether a folder is a whole exam (`--entry`) |
| `gained.py` | seconds gained: what the decisions and the motion of each robot were worth in a recorded chase ([how](../docs/SCORING.md#whose-seconds-the-brains-or-the-bodys)) |
| `film.py` | a film of a recorded game on the CPU |
| `rgb.py` | the onboard RGB camera track: a brain that gets only the picture from its robot's own camera |
| `seeker.py` | a brain for that track without a model, also as a player program |

## Both layers in one command

Every competitor of `--match` is a brain under a cerebellum, written `BRAIN@CEREBELLUM`; without `@` it runs under the
default cerebellum (`--policy`, by default `moves-robust-s2`, the policy of `policy/`).

```bash
python benchmark/play.py --match mine,rules --player "mine=command:python my_brain.py" --seeds 8 --out runs/a   # two brains, one cerebellum
python benchmark/play.py --match rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out runs/b                # one brain, two cerebellums
python benchmark/play.py --match mine@walls-clean-s4,rules@walls-clean-s4 --player "mine=command:python my_brain.py" --seeds 8 --out runs/c
```

**Starts.** `--seeds 8` plays the arena's own places, the seeds 0 to 7. From seed 1000 on (`--seeds 16 --from-seed 1000`) the evader starts anywhere on the floor
that has room and lies between 4 and 16.5 m of way from the chaser, drawn by the seed. Try an entry there. `--exam NAME --draw ROUND:VALUE` takes the first eight and eight more, which a public lottery draws (`draw.py`).

**Players that are here already:** `rules`, the fixed rules, against whom every exam is taken; `search`, which solves the chase on the map as a game of two and follows the best line of play
([`../humanoid/search.py`](../humanoid/search.py)); `still` and `wander`, which know nothing of the game; and `hider`, `edger` and `percher`, which look for holes in its rules ([`../humanoid/exploits.py`](../humanoid/exploits.py)).

The names after `@` are those of `cerebellums` in [`../leaderboard.json`](../leaderboard.json) (the field `play`):
`moves-robust-s2`, `walls-clean-s4`, `released` and more. `--cerebellum NAME=POLICY_DIR,MOVES.json,DOORS.json,MOTION.json` adds one of
your own for a run, and `--sees-robots NAME` leaves the other robot in its depth image. In a game each robot is driven by its own policy, and its driver climbs only the crossings proven
for that policy; a brain is given the map of its own robot. A competitor with `@` is recorded as
`BRAIN-on-CEREBELLUM`, and every `.result.json` names, under `brain` and `cerebellum`, what each robot ran: the policy,
its `moves.json`, `doors.json` and `motion.json`, whether it turns on the spot and whether it sees the other robot. A replay takes the cerebellums from there.

`--arena` chooses the arena: `quad12` (the default: World Chase Tag's 12 m arena), `quad8` (its 8 m arena),
`wct2026` (the 12 m Quad of its championship of 2026), `wct2021` (its garden arena of 2021), `wct2017` and `wct2016` (its arenas of 2017 and 2016), `meetup13` and `wct2015` (two arenas in one gym), `kabaddi`, `khokho`,
`parkour` or `rmua2022` (the RoboMaster 2022 Battlefield), each a
real place in its real measures ([`../arena/README.md`](../arena/README.md)). A cerebellum plays in an arena with what was
measured of it there. The rules a brain is given say which arena it is in, how large it is and where the chaser starts. The onboard RGB camera track is played in the 12 m arena only, so far.

A match ranks a layer only if the other one is the same for everyone: the tables of `analyse.py` compare competitors
whatever they are, and it is the reader who must know which layer differed.

**A match that was cut**, by a limit or by a crash, goes on with the same command and `--resume`. Every reply of a program is written down as it comes (`OUT/replies/`); a game that was cut is played again from them and goes on
after the last, so it has one course and nothing is asked twice. The record of such a game says after how many replies it was cut (`cut`).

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
invalid answer. Coordinates are numbers, not words. The simulation waits for the reply.

**On [the thinking clock](../docs/SCORING.md#the-thinking-clock)** (`--clock N`) it does not wait: every `N` tokens that a brain writes, thinking included, take one second
of the game, at the same rate for both sides. The line then also says how many it wrote, `{"reply": "...", "tokens": 812}`,
or `"tokens": 0` and `"seconds"`, its processor time for this reply, from a program that writes none (without what it got ready from the map alone when the game began). Until an answer counts the robot goes on to its last point, before the
first one it stands; and the brain is asked again as soon as its answer counts, but not before half a second has gone by. The rules that a model gets say so,
and every observation then has a field `thought`, the seconds that the last answer took. The clock runs on tokens and not on
seconds because seconds belong to the computer that serves a model and to how many it serves at once, not to the model.
Both brains think at the same time in the time of the game, and neither waits for the other. `--clock a=45,b=120` gives brains
speeds of their own, for example what each writes in a second on the same computer.

A reply comes back to the brain in `messages` as it was written, so keep it to the one JSON object. A request that a model's service
refuses is that brain's missing answer: return any reply without a JSON object, and the turn counts as invalid.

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
