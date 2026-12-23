<h1 align="center">RobotWCT: A World Chase Tag Benchmark for Humanoid Agents and Whole-Body Controllers</h1>

<p align="center">
  <a href="https://frank-zy-dou.github.io/projects/RobotWCT/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="LEADERBOARD.md">Leaderboard</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  Two Unitree G1 robots play World Chase Tag in simulation. Each has a brain, the high-level controller that decides
  where it goes, and a cerebellum, the low-level controller that moves its body. Hold one fixed and compare the other,
  in <a href="#arenas">five of World Chase Tag's own arenas</a>, rebuilt from public drawings and footage, and see
  <a href="#how-far-from-people">how far they are from people</a>.
</p>

<p align="center">
  <a href="media/benchmark_wct_g34.mp4?raw=1"><img src="media/preview_g34.webp" width="880" alt="Rendered replay: Sonnet 5.5 (red) chases and tags Opus 5.5 (blue) in the WCT arena"></a>
</p>
<p align="center">
  <sub>Game 34 of match 1: Sonnet 5.5 (red, chasing) tags Opus 5.5 (blue) after 18.82 s. A rendered replay of the
  recorded simulation, every frame one recorded state. <a href="media/benchmark_wct_g34.mp4?raw=1">Full-quality film</a>
  (1920 x 1080, 25 fps, real time). Played in version 3 of the arena (<a href="#arenas">Arenas</a>).</sub>
</p>

## What it measures

A game puts two copies of the same robot in a 12 x 12 m arena of platforms, beams and tube frames, the layout of World
Chase Tag. There an athlete starts on the Starter Plate and vaults the Frontline. A robot that only walks cannot, so
here the chaser starts on the floor behind the Frontline; it has 30 s to touch the evader.

Each robot is run by two controllers, and either one can be what is tested. Its **brain**, the high-level controller,
is shown the game every 0.5 s of simulated time and answers with one point to go to: a language model, an agent, or any
program. Its **cerebellum**, the low-level controller, takes it there: a learned depth-sensing policy that moves the
legs, with the platform crossings it has been proven to make. One driver, the same for everyone, plans the way round
the obstacles.

- **Benchmark a brain.** Give both robots the same cerebellum and different brains: a difference in results is a
  difference in the decisions. Every pair plays both roles on the same starting positions.
- **Benchmark a cerebellum.** Give both robots the same brain and each its own cerebellum
  (`--match rules@moves-robust-s2,rules@walls-clean-s4`), and measure each one alone under the reference brain: how
  often it tags, how often it falls, which crossings it can be trusted with.
- **Exact replays.** A game is deterministic: the same seed and the same answers give the same game, state for state.
  The records here replay exactly, offline, with no model (tested on x86-64 Linux with the versions of
  `requirements.txt`).
- **Thinking time is free.** The simulation waits for both answers; how long a model thinks changes only what it
  decides.
- **Falls are counted where they belong.** Between brains, a game that ends in a fall counts for neither side: it says
  little about the decisions. Between cerebellums, a fall is the loss of the one that fell. The two cerebellums trained
  for this arena fell in 1 and 0 of 64 games of the fixed rules with walls, and once in each match of 48 games.
- **CPU only.** Games, replays, tables and the plain film need no GPU.

<p align="center">
  <img src="media/still_g34_t09.48s.jpg" width="880" alt="Still of the rendered replay at 9.48 s: Sonnet 5.5 runs at 0.9 m/s, Opus 5.5 stands 7.39 m away">
</p>
<p align="center"><sub>The same game at 9.48 s. Each ring is the point a model named; each ribbon, where a robot was in the last 2 s.</sub></p>

## How far from people

A win rate between robots says who is better, not how good. So every entrant also plays a stand-in for an athlete in slow
motion ([`humanoid/person.py`](humanoid/person.py)), from standing still to full pace: 4 m/s over the floor, an excellent
time round obstacles, and over the structures at half of that. **0 %** is a stand-in that never moves, **100 %** the
stand-in at full pace playing the same field; the score is the mean of chasing and evading. Five arenas, 15 speeds, 8
starting positions: 1,200 games an entrant, here under the fixed rules, with 95 % intervals over the starting positions.

| cerebellum | human scale | as chaser | as evader | catches an athlete at | escapes an athlete at |
|---|---|---|---|---|---|
| *a jogger, 2.7 m/s* | **72 % (71 to 74)** | 72 % (70 to 75) | 72 % (70 to 74) | 2.77 m/s | 2.64 m/s |
| *a person who only walks, 1.4 m/s* | **36 % (35 to 37)** | 33 % (32 to 34) | 39 % (38 to 40) | 1.25 m/s | 1.57 m/s |
| `wct_moves_robust_s2` ([`policy/`](policy/MODEL_CARD.md)) | **10 % (9 to 11)** | 6 % (5 to 7) | 14 % (12 to 16) | 0.22 m/s | 0.75 m/s |
| `wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4/MODEL_CARD.md)) | **8 % (7 to 10)** | 6 % (5 to 7) | 10 % (8 to 13) | 0.24 m/s | 0.62 m/s |
| Super Visual Mimic's released policy | **0 % (-1 to 1)** | 2 % (1 to 2) | -1 % (-3 to 1) | 0.06 m/s | 0.25 m/s |

The last two columns are the mean speed of the fastest athlete it still beats. The stand-in plays like the people it
stands for: in the 12 m Quad two of them at full pace end a 20 s chase with a tag in 8 of 8, after 11.9 s in the mean;
the 12 athletes World Chase Tag features take 11.9 s too ([their statistics](https://www.worldchasetag.com/chasers): 330
tags in 367 chases). How it works and what it is not: [`benchmark/README.md`](benchmark/README.md#the-human-scale).

## Results: brains

Anthropic's Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 as brains, every model at medium effort, in a round robin: every
pair plays both roles on 8 starting positions, 48 games of 30 s. The match was played twice, with the same brains on the same starting
positions and another cerebellum: match 1 under `wct_moves_robust_s2` ([`policy/`](policy)), match 2 under
`wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4)).

> [!WARNING]
> Both matches were played in version 3 of the arena, which is not the real one in one respect that matters. It had
> the Sisters, two beams at the west edge, at 1.60 m instead of 1.10 m, so the chaser could walk from the Starter Plate
> round the west and under them into the arena; a robot passed where a real Sister stands in 20 and 25 of the 48 games.
> The matches stand as played and replay exactly, but they have not yet been played in version 4
> ([Arenas](#arenas)).

| brain | wins, match 1 | wins, match 2 | tags as chaser, 1 and 2 | not tagged as evader, 1 and 2 |
|---|---|---|---|---|
| Haiku 5.5 | 20 of 31 | 14 of 31 | 7 of 15, 4 of 15 | 13 of 16, 10 of 16 |
| Opus 5.5 | 18 of 32 | 17 of 31 | 5 of 16, 7 of 16 | 13 of 16, 10 of 15 |
| Sonnet 5.5 | 9 of 31 | 16 of 32 | 2 of 16, 5 of 16 | 7 of 15, 11 of 16 |

A win is a tag as chaser or an escape as evader. One game of each match ended in a fall, both times of Haiku's robot
while it chased. Such a game counts toward neither player's wins and is left out of both players' totals, so 47 games
are scored in each match and the wins add up to 47.

In match 1 the three models differ (exact permutation test over the starting positions, p = 0.026), mainly as evaders
(p = 0.005); as chasers the difference is not significant (p = 0.26). In match 2 they do not differ: p = 0.88 for wins,
0.63 as chasers, 1.00 as evaders, and Sonnet, last in match 1, is level with the others. The order of match 1 did not
carry over to another cerebellum. That is what the second layer is for: a difference between brains counts when it
holds under more than one body. The full tables, with 95 % intervals, pairwise sign tests and the fixed rules on the
same seeds, are [`records/tables/match1_wct_arena.md`](records/tables/match1_wct_arena.md) and
[`records/tables/match2_walls_clean_s4.md`](records/tables/match2_walls_clean_s4.md).

> [!IMPORTANT]
> First results, not a ranking.
> - Two matches of 48 games disagree about the order of the brains.
> - At "medium" effort Sonnet 5.5 used 124 and 103 thinking tokens per answer in the two matches, Haiku 410 and 408,
>   Opus 417 and 445. Medium is below Sonnet 5.5's default effort.
> - The driver does much of the work: different answers often lead along the same route.
> - Eight starting positions are few.
> - One of the 10,820 answers is missing. In match 2 the safety classifier of the model's API refused one request of
>   Opus three times running; that turn counts as an invalid answer ([what happened](records/README.md)).

<p align="center">
  <a href="media/benchmark_wct_g34.mp4?raw=1"><img src="media/tag_g34_t18.80s.jpg" width="880" alt="Close view of the tag: the red robot reaches the blue robot"></a>
</p>

## Results: cerebellums

Three low-level controllers under one brain: the fixed rules steer both robots, and each robot runs under its own
cerebellum. A round robin in version 4 of the arena, every pair both ways on 8 starting positions: 48 games of 30 s,
no model involved. Here a fall is the loss of the cerebellum that fell.

| cerebellum | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` ([`policy/`](policy/MODEL_CARD.md)) | 23 of 32 | 6 of 16 | 4 of 16 | 13 | 1 |
| `wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4/MODEL_CARD.md)) | 23 of 32 | 6 of 16 | 3 of 16 | 14 | 0 |
| Super Visual Mimic's released policy | 2 of 32 | 0 of 16 | 1 of 16 | 1 | 27 |

The two policies trained for this arena are level: 23 wins each, and against each other 5 and 4 tags in 8 chases each
way. The released policy fell in 27 of its 32 games, in all 16 in which it chased: the way out of the court leads
north along the west edge, and this policy, which does not turn on the spot, falls where it comes near the wall. The
games are in [`records/cerebellums_fixed_rules_quad12`](records/cerebellums_fixed_rules_quad12) and replay exactly;
each cerebellum alone under the reference brain, 64 games without walls and 64 with them, is on the
[leaderboard](LEADERBOARD.md#cerebellums). In version 3, where the chaser came from the Starter Plate, the same round
robin gave 25, 16 and 7 wins ([`records/cerebellums_fixed_rules`](records/cerebellums_fixed_rules)).

## Arenas

Every arena is a real one, today's or a past event's, in its real measures as closely as its source gives them, and
the source is named: what is tried here can be built. Five are World Chase Tag's own:

| arena | `--arena` | what it is in the world | size | source |
|---|---|---|---|---|
| **WCT Quad** | `quad12` | the competition arena of World Chase Tag, full of platforms, beams and tube frames; version 4 of its model | 12 x 12 m | World Chase Tag's specification, the drawings of an installed arena, and broadcast frames for the Sisters ([`arena/README.md`](arena/README.md)) |
| **WCT 8 m Quad** | `quad8` | World Chase Tag's small arena, the Compact Quad: two caged platforms and two frames of long boards, joined into a ring by beams | 8.1 x 8.1 m | World Chase Tag's specification for the size, the top view its licensee for the Americas shows for the layout ([`arena/make_quad8.py`](arena/make_quad8.py)) |
| **WCT Backyard, 2021** | `wct2021` | the garden arena of World Chase Tag's Backyard Flight Club: the 12 m Quad's kit in a layout of its own, two square tables, two towers with a sloping board between them, platforms in cages of tubes, a high beam with a ladder of rails, a row of beams along the hedge | 13.0 x 11.6 m | no drawing is public: measured from World Chase Tag's 4K video of the event, 748 readings in 23 frames, boards good to 2 to 3 cm ([`arena/make_wct2021.py`](arena/make_wct2021.py)) |
| **WCT 2 arena, 2017** | `wct2017` | the arena World Chase Tag built for its second championship (York Hall, London): painted boards on scaffold tubes, a front line of beams, tables, two ramps, a high table and a caged platform | 12.4 x 12.4 m | no drawing is public: measured from World Chase Tag's own match videos, 262 readings in seven frames from two camera positions ([`arena/make_wct2017.py`](arena/make_wct2017.py)) |
| **WCT arena, 2016** | `wct2016` | the arena of the first Chase Tag championship, "The Storror Chase Off" (Trinity Buoy Wharf, London): dark boards on tube frames, a front line of two beams with a low board between them, two low tables, two towers with a sloping board, three platforms and two ramps | 13.5 x 13.0 m | World Chase Tag's own plan of it for what stands where; the measures from its videos of the event, 175 readings in seven frames from four camera places ([`arena/make_wct2016.py`](arena/make_wct2016.py)) |

Four more are grounds of other kinds: two of them open, where running and turning is all that counts, and one, the
RoboMaster Battlefield, made for no chase at all but for matches of ground robots that fire at each other:

| arena | `--arena` | what it is in the world | size | source |
|---|---|---|---|---|
| **Kabaddi court** | `kabaddi` | the men's court of standard-style kabaddi: open floor | 13 x 10 m | the International Kabaddi Federation's rules, as given in Wikipedia ([`arena/kabaddi_court.xml`](arena/kabaddi_court.xml)) |
| **Kho-kho field** | `khokho` | the playfield of the Kho Kho World Cup 2025: open floor and two posts | 22 x 16 m | the World Cup's rule book and its layout drawing ([`arena/khokho_court.xml`](arena/khokho_court.xml)) |
| **Parkour park** | `parkour` | a maker's example area of parkour equipment, Lappset's Parkour S: a climbing frame, a cube on its corner, monkey bars, vault rails, balance bars and balls | 13 x 10 m | the maker's data sheets for every size, the plan in its brochure for the places ([`arena/parkour_park.xml`](arena/parkour_park.xml)) |
| **RoboMaster 2022 Battlefield** | `rmua2022` | the field of the RoboMaster 2022 University AI Challenge, built for matches of autonomous ground robots: nine fixed blocks 0.15 to 0.40 m high inside a wall 0.20 m high that carries a fence of 2 m | 8.08 x 4.48 m | the organizers' rules manual, chapter 2, with its dimensioned drawings, and the 3D model the manual links ([`arena/make_rmua2022.py`](arena/make_rmua2022.py)) |

World Chase Tag's own footage of its arenas: the 12 m Quad in
[WCT 4 - Best Chase Competition](https://www.youtube.com/watch?v=DYREcoSsHkc), the garden arena of 2021 in
[BYFC - 1v1 Parkour Tag Finals](https://www.youtube.com/watch?v=hYAtiX-8p80), the arena of 2017 in
[WCT 2 - Match 4](https://www.youtube.com/watch?v=D28gAjgfK3s) and the
[WCT 2 - Best Chase Compilation](https://www.youtube.com/watch?v=JQD8VCk1YMY), the arena of 2016 in the
[Chase Tag Championship Final: Evasion Compilation](https://www.youtube.com/watch?v=COJKU8s2pMw) and, drawn as a plan
by World Chase Tag itself, in [Explanation of Team Chase-Off rules](https://www.youtube.com/watch?v=_xxfFsWpTuQ). For
the 8 m Quad the source is its licensee's drawing.

**The 12 m Quad is in its fourth version.** Version 3, in which matches 1 and 2 were played, had the Sisters, the two
beams at the west edge, at 1.60 m and 0.8 to 1.1 m too far south: one reading on a drawing was wrong. Broadcast frames
of WCT 4 from three camera positions put their tops at 1.10 m. A robot 1.32 m tall cannot walk under the real ones, and
with them the Frontline and the structures at its ends close the south of the arena, the Starter Plate included, to a
robot that only walks, as they are built to: an athlete vaults the Frontline. So in version 4 the chaser starts on the
floor behind the Frontline, and the game is played on the floor north of it, one long way round the structures from the
court in the middle to the east side. Version 3 let the chaser walk from the Starter Plate round the west and under the
Sisters. Its files and every game played in it are kept and replay exactly (`--arena quad`), but they are games in an
arena that is not the real one ([`arena/README.md`](arena/README.md)).

<p align="center">
  <img src="media/arena_quad12.jpg" width="438" alt="The 12 m arena of World Chase Tag in a sports hall, seen from above its south-west corner: platforms, tables, long beams and tube frames inside clear walls, the Frontline's long line of beams across the south and the red Starter Plate outside it; at the west edge a blue robot and a red one stand at the two ends of a pair of low beams, the Sisters"> <img src="media/arena_quad12_close.jpg" width="438" alt="The same moment from the ground at the west edge: a blue robot at the near end of a long beam whose board is level with its chest, a red robot at the far end, a second beam of the same height in the foreground and a ladder beside it">
</p>
<p align="center"><sub>WCT Quad, 12 x 12 m, version 4: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 1, at 4.40 s. The two long beams in the right picture are the Sisters, 1.10 m high.</sub></p>

<p align="center">
  <img src="media/arena_quad8.jpg" width="438" alt="World Chase Tag's 8 m arena in a sports hall, seen from above its north-west corner: two caged platforms and two frames of long boards joined into a ring by beams, clear walls round it, the red Starter Plate at the far edge; a blue robot runs along the west side towards the corner, a red one follows"> <img src="media/arena_quad8_close.jpg" width="438" alt="The same moment from the ground at the north-west corner: the blue robot in front, the red one running up the way between the structures and the west wall, a caged platform with its plank on the left">
</p>
<p align="center"><sub>WCT 8 m Quad, 8.1 x 8.1 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 5, at 9.00 s.</sub></p>

<p align="center">
  <img src="media/arena_wct2021.jpg" width="438" alt="The garden arena of World Chase Tag's Backyard Flight Club of 2021 on a lawn in a sports hall, seen from above its south-west corner: dark boards on black tubes, two square tables and two towers with a sloping board in the middle, a platform in a cage of tubes on either side of them, a row of beams with a hoop at each end across the south, a platform with a light steel frame in the south-west and two parallel boards in the west; at the west edge a red robot runs after a blue one"> <img src="media/arena_wct2021_close.jpg" width="438" alt="The same moment from the place of the event's camera on its pole: the red robot runs up the west side past the platform in its cage of tubes, the blue one ahead of it, a board leading from the cage up to the west tower at the right">
</p>
<p align="center"><sub>WCT Backyard of 2021, 13.0 x 11.6 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 2, at 6.28 s. The right picture is taken from the place of the event's own camera, on its pole at 269.8 s of the <a href="https://www.youtube.com/watch?v=hYAtiX-8p80&t=269">video</a>.</sub></p>

<p align="center">
  <img src="media/arena_wct2017.jpg" width="438" alt="The arena of World Chase Tag 2 of 2017 on a dark stage in a sports hall, seen from above its south-west corner: grey boards on galvanized tubes, a front line of three beams across the south with the Starter Plate before it, tables, two ramps, a high table with two posts in the middle and a caged platform at the back; a blue robot and a red one behind the front line's east half"> <img src="media/arena_wct2017_close.jpg" width="438" alt="The same moment from the place of the event's camera behind the Starter Plate: the front line across the picture with its lower centre beam, a blue robot behind it and a red one at its east end, the high table and the other structures behind them">
</p>
<p align="center"><sub>WCT 2 arena of 2017, 12.4 x 12.4 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 2, at 10.00 s. The right picture is taken from the place of the camera that stood behind the Starter Plate at the event.</sub></p>

<p align="center">
  <img src="media/arena_wct2016.jpg" width="438" alt="The arena of the first Chase Tag championship of 2016 in a sports hall, seen from above its south-west corner: dark boards on dark tubes, a front line of two beams with a low board between them across the south, two low tables, two towers with a sloping board and a platform with a yellow board behind them, two beams, a ramp and two platforms along the west, a beam with a ramp in the east; a red robot runs after a blue one in the middle"> <img src="media/arena_wct2016_close.jpg" width="438" alt="The same moment from the place of the camera that stood high behind the start in 2016: the red robot runs between the front line and the two low tables towards the blue one, the two towers and the sloping board behind them">
</p>
<p align="center"><sub>WCT arena of 2016, 13.5 x 13.0 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 3, at 10.20 s. The right picture is taken from the place of the camera that stood high behind the start at the event.</sub></p>

<p align="center">
  <img src="media/arena_kabaddi.jpg" width="438" alt="The kabaddi court from above a corner: a blue court with orange lobbies and white lines, two robots running in its middle"> <img src="media/arena_kabaddi_close.jpg" width="438" alt="The same moment from the court's edge: a blue robot runs towards the camera, a red one behind it">
</p>
<p align="center"><sub>Kabaddi court, 13 x 10 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 2, at 22.68 s.</sub></p>

<p align="center">
  <img src="media/arena_khokho.jpg" width="438" alt="The kho-kho field from above a corner: a blue field with yellow lanes and a white post at each end, two robots running across the lanes"> <img src="media/arena_khokho_close.jpg" width="438" alt="The same moment from the field's side: a red robot chases a blue one over the lanes, a post behind them">
</p>
<p align="center"><sub>Kho-kho field, 22 x 16 m: the same two cerebellums, seed 1, at 6.04 s.</sub></p>

<p align="center">
  <img src="media/arena_parkour.jpg" width="438" alt="The parkour park from above a corner: a yellow surface with white dots and dashes; an info sign and vault rails in front, a cube standing on its corner in the middle, monkey bars on curved supports behind it, a climbing frame of tubes and balls on the right, two robots between the cube and the frame"> <img src="media/arena_parkour_close.jpg" width="438" alt="The same moment from the ground, from the other side: a blue robot runs past balance bars, a red one follows beside a grey ball, behind them the climbing frame with its two platforms, the cube on its corner at the right">
</p>
<p align="center"><sub>Parkour park, 13 x 10 m: the same two cerebellums, seed 5, at 7.60 s. Every picture is a recorded state, rendered as the film above; full size: <a href="media">media/</a>.</sub></p>

<p align="center">
  <img src="media/arena_rmua2022.jpg" width="438" alt="The RoboMaster 2022 Battlefield in a sports hall, seen from above its south-west corner: a grey field inside a low wall that carries a fence of posts and rails, nine grey blocks, squares painted on the floor in yellow, red and blue, an outpost on its stand in each corner; a red robot and a blue one between the blocks"> <img src="media/arena_rmua2022_close.jpg" width="438" alt="The same moment from inside the field at its south side: the red robot in front on the left, the blue one beyond a block on the right, the fence and the stands behind them">
</p>
<p align="center"><sub>RoboMaster 2022 Battlefield, 8.08 x 4.48 m: the same two cerebellums, seed 2, at 5.44 s. The clear panels of its fence are not drawn. The whole game as a film: <a href="media/rmua2022_g13.mp4?raw=1">media/rmua2022_g13.mp4</a>.</sub></p>

The 8 m Quad is built to be vaulted: its boards and beams stand at about 1.15 m and close a ring, and a robot that
only walks stays outside it. There the chaser starts on the floor in front of the Starter Plate, and a game is a chase
along the floor round the ring's west and south, which ends blind: under the two trained cerebellums 47 to 55 of 64
chases end in a tag, against 32 to 41 in the 12 m Quad. The garden arena of 2021 looks open and, for a robot, is not:
bars and struts join its structures and close the ways that an athlete steps or slides through, so the lawn left to a
walking robot, 63 m2, is one long way round, 32 m from end to end; there 30 to 48 of 64 chases end in a tag. It is
measured from World Chase Tag's own 4K video, taken from every side, to centimetres
([`arena/README.md`](arena/README.md#the-garden-arena-of-the-backyard-flight-club-2021)). The arena of 2017 is an open
one: each of its structures is something to go round, but its floor is one piece of 87 m2 and its front line can be
passed at both ends; there too 32 to 41 of 64 chases end in a tag. No drawing of it is public either: it is measured
from match videos taken from two places and is good to 0.1 to 0.3 m, not to centimetres
([`arena/README.md`](arena/README.md#the-arena-of-world-chase-tag-2-2017)). The arena of 2016, its predecessor, is
measured the same way, with World Chase Tag's own plan of it as the guide
([`arena/README.md`](arena/README.md#the-arena-of-the-first-championship-2016)): a larger floor, 116 m2 in one piece,
and again a front line to go round; there 20 to 31 of 64 chases end in a tag. The two courts are played as this
benchmark's chase, not by the rules of their sports, and in the parkour park nothing is climbed: the robots go round
its frames and under its monkey bars. All matches between language models so far were played in version 3 of the 12 m
Quad. The three cerebellums have met in every arena, the fixed rules on both sides and each robot under its own, 48
games an arena:

| cerebellum | WCT Quad: wins, own falls | WCT 8 m Quad | WCT Backyard, 2021 | WCT 2 arena, 2017 | WCT arena, 2016 | Kabaddi court | Kho-kho field | Parkour park | RoboMaster 2022 Battlefield |
|---|---|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | 23 of 32, 0 | 24 of 32, 0 | 22 of 32, 1 | 23 of 32, 0 | 22 of 32, 0 | 22 of 32, 0 | 23 of 32, 1 | 25 of 32, 0 | 19 of 32, 1 |
| `wct_moves_robust_s2` | 23 of 32, 1 | 23 of 32, 2 | 24 of 32, 0 | 17 of 32, 2 | 20 of 32, 1 | 16 of 32, 3 | 19 of 32, 1 | 22 of 32, 1 | 20 of 32, 2 |
| Super Visual Mimic's released policy | 2 of 32, 27 | 1 of 32, 24 | 2 of 32, 22 | 8 of 32, 14 | 6 of 32, 11 | 10 of 32, 15 | 6 of 32, 12 | 1 of 32, 16 | 9 of 32, 14 |

The two trained cerebellums are level, or within two wins, in the 12 m Quad, in its small sister, in the arenas of
2021 and 2016 and on the RoboMaster Battlefield, and `wct_walls_clean_s4` is ahead in the other four; the released
policy is last everywhere. What
separates the cerebellums on open floor is the wall round it: with both robots under one cerebellum and the walls in
place, the policy trained with walls in its clips fell in 0, 1, 0, 0, 3, 1, 3 and 2 of 64 games (Quad, 8 m Quad, the
arenas of 2021, 2017 and 2016, kabaddi, kho-kho, park), the one trained without them in 1, 6, 4, 3, 5, 8, 7 and 3, and
the released policy in 56, 64, 60, 42, 40, 46, 36 and 47: in the 8 m Quad it must turn in a way a metre wide, cannot
turn on the spot, and falls at the wall in every game. On the two courts without their walls nobody fell in more than
4 of 64; in the park, where tubes and balls stand in the way, the three fell in 3, 6 and 16 of 64 without walls.
The RoboMaster Battlefield has a fence of its own, 2 m high on the wall of 0.20 m at its lines: the benchmark's walls
are never reached there, the games with and without them are the same, and the three fell in 0, 5 and 41 of 64. What
trips a robot there lies below its knee, the blocks of 0.15 and 0.40 m: in each of the 5 falls of
`wct_moves_robust_s2` the robot had touched one in its last second.
Outside the 12 m Quad, `walls-clean-s4` is the cerebellum for a match between brains. Play there with:

```bash
python benchmark/play.py --arena quad8 --policy walls-clean-s4 --match rules,echo --seeds 2 --out runs/quad8
python benchmark/play.py --arena wct2021 --policy walls-clean-s4 --match rules,echo --seeds 2 --out runs/wct2021
python benchmark/play.py --arena wct2017 --policy walls-clean-s4 --match rules,echo --seeds 2 --out runs/wct2017
python benchmark/play.py --arena wct2016 --policy walls-clean-s4 --match rules,echo --seeds 2 --out runs/wct2016
python benchmark/play.py --arena kabaddi --policy walls-clean-s4 --match rules,echo --seeds 2 --out runs/kabaddi
python benchmark/play.py --arena khokho --match rules@walls-clean-s4,rules@moves-robust-s2 --seeds 8 --out runs/khokho
python benchmark/play.py --arena parkour --policy walls-clean-s4 --match rules,echo --seeds 2 --out runs/parkour
python benchmark/play.py --arena rmua2022 --policy walls-clean-s4 --match rules,echo --seeds 2 --out runs/rmua2022
```

## Leaderboard: brain and cerebellum

Every entry names two things.

| | what it is | what it does |
|---|---|---|
| **Brain** | the high-level controller | decides, every 0.5 s, where its robot goes: a language model, an agent, any program |
| **Cerebellum** | the low-level controller | moves the body there: a learned policy, with the crossings its driver has proven |

There are two tracks, by what a brain is given:

| track | what the brain is given | status |
|---|---|---|
| **Global information** | where both robots are, the map of the arena, the planned ways | open: every result on this page |
| **Onboard RGB camera** | only the picture from the robot's own camera: no positions, no map | open: one brain without a model so far, the line to beat |

<p align="center">
  <img src="media/onboard_camera.png" width="880" alt="Four pictures from the robots' own cameras: the arena from the Starter Plate with the blue evader far off, the plate from the court, the red chaser arriving beside the evader, and the arena after it turned away">
</p>
<p align="center"><sub>All that a brain of the camera track is given: the picture from its robot's chest, 384 x 256, looking ahead and down. The chaser is red, the evader blue. These four are from a game in version 3 of the arena, where the chaser started on the Starter Plate.</sub></p>

Every brain and every cerebellum is listed with its source: who makes the model and how it was called, who trained the
policy and with what ([entries and their sources](LEADERBOARD.md#entries-and-their-sources)). So far the brains are
Anthropic's Claude models, two open-weight Qwen models and two programs of this repository; the cerebellums are two
policies trained here with Super Visual Mimic's training code, and the policy its authors released. Three games of
the Qwen models are rendered as films like the one above ([`media`](media)).

[`LEADERBOARD.md`](LEADERBOARD.md) keeps the board of both layers. For brains: the matches between them under each
cerebellum, and a reference match against the fixed rules that any brain can play offline. For cerebellums: each one
measured under the same reference brain, and the matches between them, each robot under its own. Its tables are counted
from the records by [`benchmark/leaderboard.py`](benchmark/leaderboard.py), and an entry stays only as long as its
records replay.

**Pull requests are welcome**, with a new brain ([how to enter](LEADERBOARD.md#enter-a-brain)) or a new cerebellum
([how to enter](LEADERBOARD.md#enter-a-cerebellum)).

## Quick start

Python 3.11; tested on x86-64 Linux. `fetch_svm.py` needs git and the network once.

```bash
pip install -r requirements.txt
python humanoid/fetch_svm.py          # the robot model and released policy of Super Visual Mimic (Apache-2.0), pinned
bash tools/check.sh                   # policy hashes, syntax, arena model, tables from the records: seconds, no download
```

**Replay match 1, offline.** The 48 games again from the models' recorded replies, with every observation, outcome and
state compared with the record (about 4 minutes on 16 cores). After `fetch_svm.py`, the replay is exact on x86-64 Linux
with the versions of `requirements.txt`; elsewhere floating point can differ, and the replay reports the first decision
where it does. Each run needs a new `--out` folder:

```bash
python benchmark/play.py --replay records/match1_wct_arena --out runs/replay --workers 16
python benchmark/play.py --replay records/match1_wct_arena --out runs/replay34 --games g34_sonnet_vs_opus_seed5
```

Match 2 and the matches between the cerebellums replay the same way (`records/match2_walls_clean_s4`,
`records/cerebellums_fixed_rules_quad12`, `records/cerebellums_fixed_rules`): every record names its arena and the
cerebellum of each robot, and is replayed there, whatever `--arena` says.

**Play games, offline.** The fixed rules against the same rules read through the text a model gets:

```bash
python benchmark/play.py --match rules,echo --seeds 2 --out runs/first
```

**Match two cerebellums, offline.** After `@` a competitor names the low-level controller its robot runs under, so the
two robots of a game can run under different ones. Here the same brain, the fixed rules, steers both:

```bash
python benchmark/play.py --match rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out runs/cerebellums
```

**Play from the camera only.** The same game, but a brain gets one picture every 0.5 s and nothing else, and answers
in its robot's own frame ([`benchmark/README.md`](benchmark/README.md#the-onboard-rgb-camera-track)). `seeker` is a
brain without a model that looks for the other robot's colour:

```bash
python benchmark/play.py --track rgb --match seeker,rules --seeds 2 --keep-pictures --out runs/camera
```

**Put your own model in.** Any program that reads a turn as one JSON line on its input and writes one JSON line back
can play ([`benchmark/players.py`](benchmark/players.py)). [`examples/command_player.py`](examples/command_player.py) is
such a program without a model behind it, and [`examples/openai_player.py`](examples/openai_player.py) is one for a
model behind an OpenAI-compatible chat API (vLLM, llama.cpp, a hosted service), the player of the two Qwen brains on
the [leaderboard](LEADERBOARD.md). A program that calls a model gives it `system` as the system prompt and
`input` as the one message, as in match 1, and passes on the reply ([`benchmark/README.md`](benchmark/README.md)):

```bash
python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 8 --out runs/mine
```

Every run writes, for every game, its result, every observation and answer, and the states at 25 Hz, then `match.md`
with the tables. **Film a game** on the CPU, for any recorded game:

```bash
python benchmark/film.py records/match1_wct_arena g34_sonnet_vs_opus_seed5 --out runs/films
```

## How a game works

| layer | what it does | code |
|---|---|---|
| **brain** (the player) | reads the rules and the map once, then one observation every 0.5 s; answers `{"go": [x, y]}`, `{"go": [x, y], "gait": "walk"}` or `{"stand": true}` | [`benchmark/brief.py`](benchmark/brief.py), [`humanoid/agents.py`](humanoid/agents.py) |
| driver | plans the way round the obstacles on a floor map, chooses walking or running, and climbs only where it has proven a crossing | [`humanoid/navigate.py`](humanoid/navigate.py), [`humanoid/doors.py`](humanoid/doors.py) |
| **cerebellum** (the controller) | a depth-sensing policy, one for each robot ([`policy/`](policy/MODEL_CARD.md) unless another is named), turns a direction command into 29 joint targets at 50 Hz | [`humanoid/svm.py`](humanoid/svm.py) |
| simulation | both robots in one MuJoCo world, each seeing the other in its depth image | [`humanoid/svm.py`](humanoid/svm.py), [`arena/`](arena) |
| referee | a touch is a tag; 30 s without one is an escape; a robot that falls loses | [`humanoid/game.py`](humanoid/game.py) |

A model sees, every turn: the time, both robots' positions, headings, speeds and footing, where its last answer is
taking it, the distance along the way to it, and the way from the chaser to the evader. It never sees the depth image
or joint states. A point too close to an obstacle is moved clear of it, and the observation says where to.

### Why the controller had to be retrained

With Super Visual Mimic's released policy, 50 of 64 games between the fixed rules ended in a fall once the arena, then
in its version 3, had its boundary walls. A benchmark of decisions cannot be decided by falls. So the policy was
retrained on clips made for the arena, with turns on the spot added, and the driver crosses a platform only where it
succeeded at least 90 % of the time in 24 trials from anywhere. In version 4 of the arena (the same games in version 3
are in the two model cards):

| 64 games of the fixed rules | tags, no walls | falls, no walls | tags, walls | falls, walls |
|---|---|---|---|---|
| released policy | 16 | 5 | 7 | 56 |
| [`policy/`](policy/MODEL_CARD.md) (`wct_moves_robust_s2`) | 32 | 3 | 39 | 1 |
| [`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4/MODEL_CARD.md), trained with walls in its clips | 41 | 0 | 32 | 0 |

## Another cerebellum

Three low-level controllers come with this folder. Each has a name to play under:

| name | what | where |
|---|---|---|
| `moves-robust-s2` | the default: the controller of match 1 | [`policy/`](policy), [`data/wct_moves_robust_s2`](data/wct_moves_robust_s2) |
| `walls-clean-s4` | the controller of match 2, trained with walls in its clips | [`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4), [`data/wct_walls_clean_s4`](data/wct_walls_clean_s4) |
| `released` | Super Visual Mimic's own policy; it never learned to turn on the spot | fetched by `fetch_svm.py`, [`data/released_policy`](data/released_policy) |

`--policy NAME` puts every competitor under that controller; `BRAIN@NAME` in `--match` puts one competitor under it:

```bash
python benchmark/play.py --match rules,echo --policy walls-clean-s4 --seeds 2 --out runs/walls
python benchmark/play.py --match rules@walls-clean-s4,rules@released --seeds 2 --out runs/two
```

A policy of your own must be exported by Super Visual Mimic's training code for the same robot and camera
(`policy.onnx` and `meta.json`) and turn on the spot, as the one in `policy/` does. It needs its moves and proven
crossings, measured once, as they were for the ones here. Then it can meet the others:

```bash
python humanoid/moves.py --out runs/mine --policy DIR --seeds 4 --workers 16 --arena arena/wct_quad_v4.xml
python humanoid/doors.py --moves runs/mine/moves.json --out runs/mine --policy DIR --spot-turns --workers 16 --arena arena/wct_quad_v4.xml
python benchmark/play.py --match rules@mine,rules@moves-robust-s2 --cerebellum mine=DIR,runs/mine/moves.json,runs/mine/doors.json --seeds 8 --out runs/mine_vs_s2
```

The recipe that made both policies is in [`training/`](training), and how to enter one on the board in
[`LEADERBOARD.md`](LEADERBOARD.md#enter-a-cerebellum).

## Rendering

The film and the pictures above come from [`render/`](render): the recorded states, the arena as it was simulated, and
the visual meshes of the Unitree G1, in Blender's path tracer with physical materials and lights. Every frame is one
recorded state. Only the hall around the arena and the materials are invented. See [`render/README.md`](render/README.md).

<p align="center">
  <img src="media/plain_vs_rendered_t09.48s.jpg" width="880" alt="The plain replay and the rendered one at 9.48 s, from the same camera">
</p>
<p align="center"><sub>9.48 s from the camera of the plain replay: as simulated (left, MuJoCo's own ray casting, <code>benchmark/film.py</code>) and rendered (right).</sub></p>

## Layout

| path | contents |
|---|---|
| [`arena/`](arena) | the arenas in MuJoCo: the WCT Quad (version 4, measured from drawings and broadcast frames; version 3 beside it for its records), World Chase Tag's 8 m Quad, its arenas of 2021, 2017 and 2016 (measured from its videos), a kabaddi court, a kho-kho field and a parkour park, each with boundary walls; the Quad's checks |
| [`humanoid/`](humanoid) | the robot in MuJoCo, the policy at its controls, floor map, driver, crossings, the game and its referee |
| [`benchmark/`](benchmark) | players, matches and replays, the briefing a model gets, the tables, the plain film |
| [`LEADERBOARD.md`](LEADERBOARD.md), [`leaderboard.json`](leaderboard.json) | the board of brains and cerebellums, and the list of what is entered |
| [`policy/`](policy) | the default cerebellum, the controller of match 1, with its [model card](policy/MODEL_CARD.md) |
| [`policies/`](policies) | further cerebellums: the controller of match 2, with its [model card](policies/wct_walls_clean_s4/MODEL_CARD.md) |
| [`data/`](data) | the moves and proven crossings of every cerebellum, and its games between the fixed rules |
| [`records/`](records) | every observation, answer, reply and state of the recorded matches, between brains and between cerebellums |
| [`render/`](render) | the photographic replay |
| [`training/`](training) | how the policies were trained |
| [`examples/`](examples) | a player program for the command protocol, without a model |
| [`media/`](media) | the film and the pictures |
| [`tools/check.sh`](tools/check.sh) | a check of this folder that needs no download |
| [`LICENSES/`](LICENSES), [`NOTICE`](NOTICE) | the licence texts and notices of the parts that come from others |

## Not included

| what | why | where to get it |
|---|---|---|
| Super Visual Mimic's robot model, released policy and source | its own repository and licence | `python humanoid/fetch_svm.py`, at pinned commits |
| the model calls behind matches 1 and 2 | each was one run of the Claude Code command-line client in a sandbox, by a runner that is not part of this release; every reply they gave is in `records/` | |
| training snapshots and clip sets | large; the recipe in `training/` makes them | |
| the visual meshes of the G1 | Unitree's description (BSD-3-Clause), in MuJoCo Menagerie or mjlab | see `render/README.md` |

## Licence

No licence has been chosen yet for the original work in this folder, the policy weights included: its authors keep all
rights. The parts that come from others keep their own terms. The two files adapted from Super Visual Mimic stay under
the Apache License 2.0, and the robot model inside the `wct.mjb` files of `records/` is under Unitree's BSD 3-Clause
licence. Both texts are in [`LICENSES/`](LICENSES), and every notice is in [`NOTICE`](NOTICE). World Chase Tag is a
trademark of its owners; this benchmark is not affiliated with it.

## Citation

```bibtex
@misc{dou2026robotwct,
  title        = {{RobotWCT}: A World Chase Tag Benchmark for Humanoid Agents and Whole-Body Controllers},
  author       = {Dou, Zhiyang and Matusik, Wojciech},
  year         = {2026},
  howpublished = {\url{https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/main/Benchmark_WCT}}
}
```
