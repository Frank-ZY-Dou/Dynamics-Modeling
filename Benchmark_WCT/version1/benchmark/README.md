# benchmark: players, matches, replays and tables

| file | contents |
|---|---|
| `play.py` | games and round robins between competitors, each a brain under a low-level controller (`BRAIN@CEREBELLUM`), and replays of recorded games with a check of every state |
| `players.py` | players without a model service: the recorded replies of a game, and a program of your own |
| `brief.py` | what a language model is told: the rules, the map, and every field of the observation explained |
| `analyse.py` | the tables of a match: each player in both roles, each pair on the same seeds, exact permutation and sign tests, Wilson intervals |
| `scoring.py` | how a chase is scored: an entrant's two abilities, every pair as a match of 16 chases, and the exact test ([`../docs/SCORING.md`](../docs/SCORING.md)); prints them for any folder of games |
| `countings.py` | the human scale counted in three other ways: does the order hang on the way of counting? |
| `strict.py` | the recorded games under World Chase Tag's own line and its tag by hand |
| `start_checks.py` | do the clear differences between the cerebellums come again from other starts? |
| `arena_leads.py` | does the same cerebellum come first in an arena again from other starts, and how often would it if arenas did not matter? |
| `hiding_places.py` | how often a chaser stops short of an evader that stands in a narrow place |
| `film.py` | a film of a recorded game on the CPU |
| `rgb.py` | the onboard RGB camera track: a brain that gets only the picture from its robot's own camera |
| `seeker.py` | a brain for that track without a model, also as a player program |
| `human_scale.py` | the human scale: an entrant's games against a stand-in for an athlete at every speed, and the score they give |
| `leaderboard.py` | writes the tables of [`../LEADERBOARD.md`](../LEADERBOARD.md) from the records and `leaderboard.json` |

## Both layers in one command

Every competitor of `--match` is a brain under a cerebellum, written `BRAIN@CEREBELLUM`; without `@` it runs under the
default cerebellum (`--policy`, by default `moves-robust-s2`, the policy of `policy/`).

```bash
python benchmark/play.py --match mine,rules --player "mine=command:python my_brain.py" --seeds 8 --out runs/a   # two brains, one cerebellum
python benchmark/play.py --match rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out runs/b                # one brain, two cerebellums
python benchmark/play.py --match mine@walls-clean-s4,rules@walls-clean-s4 --player "mine=command:python my_brain.py" --seeds 8 --out runs/c
```

**Starts.** `--seeds 8` plays the board's, the seeds 0 to 7. From seed 1000 on (`--seeds 16 --from-seed 1000`) the evader starts anywhere on the floor
that has room and lies far enough from the chaser, drawn by the seed: places that nobody can have prepared for. Try an entry there, and check a rank there.
Two brains that know nothing of the game, `still` and `wander`, show what a score is worth (`--match wander,rules`).
A third one needs no model either: `search` solves the chase on the map as a game of two and follows the best line of play ([`humanoid/search.py`](../humanoid/search.py)). Its settings were chosen
on 112 starts from seed 1000 on, where it stays free up to 5.5 s longer than the fixed rules; from 48 starts that nothing was chosen on (`--from-seed 2000`) it is 0.6 s (p = 0.60): a reminder of what a tuned score is worth.

**The boundary line.** The driver's map ends at the line but gives it no room, so a robot may walk right beside it and step over. `--line-margin 0.15` counts the
line as an obstacle that begins 0.15 m inside it, for both robots: ways and goals keep off it as they keep off a structure. Robots still step over it, but in fewer games
and for a shorter time. It is off by default, and games with it are a setting of their own, not to be compared with the board's: a brain is given the smaller floor in
its map, and its rules do not mention it. The evader starts where it does without it. A small arena may
not have the room: 0.15 m leave the evader of the fixed rules 101 of 321 goals in `quad12`, but 2 of 93 in `quad8` and none in `flight2018`, where such a game ends
with an error; in the superseded `quad` it closes ways, and robots fall in 42 of 64 games instead of 2. A `.result.json` names the margin (`line_margin`) only where it was on, and a replay takes it from there.

The names after `@` are those of `cerebellums` in [`../leaderboard.json`](../leaderboard.json) (the field `play`):
`moves-robust-s2`, `walls-clean-s4` and `released`. `--cerebellum NAME=POLICY_DIR,MOVES.json,DOORS.json` adds one of
your own for a run. In a game each robot is driven by its own policy, and its driver climbs only the crossings proven
for that policy; a brain is given the map of its own robot. A competitor with `@` is recorded as
`BRAIN-on-CEREBELLUM`, and every `.result.json` names, under `brain` and `cerebellum`, what each robot ran: the policy,
its `moves.json` and `doors.json`, and whether it turns on the spot. A replay takes the cerebellums from there.

`--arena` chooses the arena: `quad12` (the default: World Chase Tag's 12 m arena, version 4), `quad8` (its 8 m arena),
`wct2026` (the 12 m Quad of its championship of 2026), `wct2021` (its garden arena of 2021), `wct2017` and `wct2016` (its arenas of 2017 and 2016), `meetup13` and `wct2015` (two arenas in one gym), `kabaddi`, `khokho`,
`parkour` or `rmua2022` (the RoboMaster 2022 Battlefield), each a
real place in its real measures ([`../arena/README.md`](../../arena/README.md)). A cerebellum plays in an arena with what was
measured of it there. `quad` is version 3 of the 12 m arena, superseded and kept for the games recorded in it. The
rules a brain is given say which arena it is in, how large it is and where the chaser starts; in version 3 they are
word for word those of matches 1 and 2. The onboard RGB camera track is played in the 12 m arena only, so far.

A match ranks a layer only if the other one is the same for everyone: the tables of `analyse.py` compare competitors
whatever they are, and it is the reader who must know which layer differed.

## The human scale

`human_scale.py` measures an entrant, a brain on a cerebellum, by people. Tag is a game of two: a win rate between
robots says who is better, not how good, since two slow players share their wins as two fast ones do. So every entrant
meets the same field of opponents, and the field has a human meaning.

```bash
python benchmark/human_scale.py --cerebellum moves-robust-s2,walls-clean-s4 --arena quad12 --out runs/human --workers 16
python benchmark/human_scale.py --brain mine --player "mine=command:python my_brain.py" --cerebellum moves-robust-s2 --out runs/human_mine
python benchmark/human_scale.py --brain mine --player "mine=command:python my_brain.py" --search --keep --out runs/human_mine   # 64 games in place of 240
python benchmark/human_scale.py --check records/human_scale        # the leaderboard's numbers from its games
```

**The opponent** is a stand-in for an athlete in slow motion ([`../humanoid/person.py`](../humanoid/person.py)). Its body
is the robot's, carried along, so that a touch is a touch between the same two shapes; it never falls. At full pace it
runs at 4 m/s over the floor and crosses platforms, boards and frames at half of that, which no robot here can. 4 m/s is
the pace of an excellent run round obstacles in a space of the arena's size: the Illinois agility course, about 60 m
round cones, in 15 s (below 15.2 s is rated excellent for men:
[norms](https://www.topendsports.com/testing/norms/illinois.htm), [Davis et al., 2000](../../docs/REFERENCES.md#davis2000)). As chaser it takes the
quickest way to the robot; as evader it goes where it stays safe the longest. It stops only on floor that a robot can
reach.

**The field** is that athlete at 15 speeds from standing still to full pace, in both roles, on 8 starts, in
five of World Chase Tag's arenas: 1,200 games an entrant, 30 s each. A tag as chaser wins, an escape as evader wins, a fall
loses.

**The score.** For each role, the area under the share of games won over the opponent's speed is the mean speed of the
fastest athlete the entrant still beats. As the human-normalized scores of video games are ([Mnih et al., 2015](../../docs/REFERENCES.md#mnih2015)), it is set between two entrants that play the same field: 0 % is a stand-in
that never moves, 100 % the stand-in at full pace. The score is the mean of the two roles, with a 95 % interval from
drawing the starts again ([Efron, 1979](../../docs/REFERENCES.md#efron1979)).

**Does it play like a person?** Its legs are set by the agility course and its mind by rules; none of its numbers was
fitted to a game of tag. In the 12 m Quad two of them at full pace end a 20 s chase with a tag in 8 of 8, after 11.9 s in
the mean. World Chase Tag's own statistics of the 12 athletes it features give 330 tags in 367 chases, which last 11.9 s
in the mean ([World Chase Tag, 2026a](../../docs/REFERENCES.md#wct2026a)).

**A brain that costs something.** A language model answers up to 60 times a game, and one arena is 240 games. With
`--search` it is 64: for each role and starting position the program looks for the fastest athlete the entrant still
beats by halving what is left of the speeds, 4 games in place of 15. That takes for granted that whoever beats an athlete
beats every slower one, so the odd win against a fast one is missed. Nor is it always so: a slow athlete can hide where a
robot does not reach, and a faster one runs out and is caught. In the full field of the three controllers a loss lies
below a win in 68 of 240 columns of paces, so a search is a rough instrument, and one game can move it far. On the recorded games of the three controllers of
the leaderboard it gives 8.6, 7.6 and −0.4 % in place of 10.0, 8.3 and 0.3 %: the same order, about a point lower. So
compare a score found by search with others found by search. `--keep` keeps every game for `play.py --replay`, and a run
that stopped goes on from the games it has. A brain that reads the rules as text (`system`, below) is told what this
opponent is and what it can do that a robot cannot. The brains on the [leaderboard](../LEADERBOARD.md#brains-on-the-human-scale)
were measured this way on 4 starting positions, the fixed rules among them ([`../records/human_scale_brains`](../records/human_scale_brains)):

```bash
python benchmark/human_scale.py --brain mine --player "mine=command:python my_brain.py" --cerebellum moves-robust-s2 --arena quad12 --seeds 4 --search --keep --out records/human_scale_brains
```

The folder keeps the tables it has, and `human_scale.json` then says of every brain how many points it is over the fixed
rules on the same cerebellum, with an interval over the starting positions drawn alike for both.

**Limits.** It is a model, not a person: it turns at once, never tires, does not feint, and is as tall as the robot. A
score says how an entrant fares against this stand-in. The field is the same for every entrant, so scores can be
compared with one another more safely than with a real athlete.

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

**On [the thinking clock](../docs/SCORING.md#the-thinking-clock)** (`--clock N`) it does not wait: every `N` tokens that a brain writes, thinking included, take one second
of the game, at the same rate for both sides. The line then also says how many it wrote, `{"reply": "...", "tokens": 812}`,
or `"tokens": 0` from a program that writes none. Until an answer counts the robot goes on to its last point, before the
first one it stands; and the brain is asked again at the first half second after that. The rules that a model gets say so,
and every observation then has a field `thought`, the seconds that the last answer took. The clock runs on tokens and not on
seconds because seconds belong to the computer that serves a model and to how many it serves at once, not to the model.
Both brains think at the same time in the time of the game, and neither waits for the other. `--clock a=45,b=120` gives brains
speeds of their own, for example what each writes in a second on the same computer.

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
