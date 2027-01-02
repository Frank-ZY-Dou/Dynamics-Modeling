# Arenas

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Results](RESULTS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Usage](USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: every arena, what it is in the world, and where its measures come from.

Every arena in the two tables is a real one, today's or a past event's, in its real measures as closely as its source gives them, and
the source is named: what is tried here can be built. [Those whose ground goes up and down](#arenas-whose-ground-goes-up-and-down) are drawn
by a number, as many as one likes. Nine are World Chase Tag's own:

| arena | `--arena` | what it is in the world | size | source |
|---|---|---|---|---|
| **WCT Quad** | `quad12` | the competition arena of World Chase Tag, full of platforms, beams and tube frames; version 4 of its model | 12 x 12 m | World Chase Tag's specification, two drawings of an installed arena (Chase Alphen's), and broadcast frames for the Sisters ([`arena/README.md`](../arena/README.md)) |
| **WCT 7 Quad, 2026** | `wct2026` | the same arena as it stood at the world championship of June 2026, near Paris: board for board the layout above, in the measures of that event | 12.1 x 12.0 m | measured from World Chase Tag's broadcast, 3,043 readings in 22 frames, boards good to about 1 cm but for the scale (3 %) ([`arena/make_wct2026.py`](../arena/make_wct2026.py)) |
| **WCT 8 m Quad** | `quad8` | World Chase Tag's small arena, the Compact Quad: two caged platforms and two frames of long boards, joined into a ring by beams | 8.1 x 8.1 m | World Chase Tag's specification for the size, the top view its licensee for the Americas shows for the layout ([`arena/make_quad8.py`](../arena/make_quad8.py)) |
| **WCT Backyard, 2021** | `wct2021` | the garden arena of World Chase Tag's Backyard Flight Club: the 12 m Quad's kit in a layout of its own, two square tables, two towers with a sloping board between them, platforms in cages of tubes, a high beam with a ladder of rails, a row of beams along the hedge | 13.0 x 11.6 m | no drawing is public: measured from World Chase Tag's 4K video of the event, 748 readings in 23 frames, boards good to 2 to 3 cm ([`arena/make_wct2021.py`](../arena/make_wct2021.py)) |
| **Blacklist Flight Club, 2018** | `flight2018` | two dark platforms at opposite ends, two T-shaped structures, a narrow beam and three tube frames, in a shopping centre in Noisy-le-Grand near Paris | 7.1 x 7.2 m | [two recordings](../arena/measure/flight2018.md), one from the side and one from above, 256 readings in 10 frames; measured a second time apart from that, 6 cm away. [Model and limits](../arena/README.md#the-blacklist-flight-club-2018) |
| **WCT 2 arena, 2017** | `wct2017` | the arena World Chase Tag built for its second championship (York Hall, London): painted boards on scaffold tubes, a front line of beams, tables, two ramps, a high table and a caged platform | 12.4 x 12.4 m | no drawing is public: measured from World Chase Tag's own match videos, 262 readings in seven frames from two camera positions ([`arena/make_wct2017.py`](../arena/make_wct2017.py)) |
| **WCT arena, 2016** | `wct2016` | the arena of the first Chase Tag championship, "The Storror Chase Off" (Trinity Buoy Wharf, London): dark boards on tube frames, a front line of two beams with a low board between them, two low tables, two towers with a sloping board, three platforms and two ramps | 13.5 x 13.0 m | World Chase Tag's own plan of it for what stands where; the measures from its videos of the event, 175 readings in seven frames from four camera places ([`arena/make_wct2016.py`](../arena/make_wct2016.py)) |
| **WCT Meetup 13, 2016** | `meetup13` | the arena of a meetup in March 2016 (The Chainstore, London): vault boxes joined by single tubes, a six-sided box, benches, a low rail and a tractor's tyre on a gym's rubber floor | 11.1 x 9.6 m | no drawing is public: measured from World Chase Tag's video of the day, 1,213 readings in 29 frames, boxes good to 2 cm ([`arena/make_meetup13.py`](../arena/make_meetup13.py)) |
| **Chainstore, 2015** | `wct2015` | the parkour gym in which World Chase Tag filmed Ultimate Tag in December 2015, an early form of its game: open floor with boxes and bars in the west, blocks, a platform, stairs, decks and frames in the east | 20.8 x 11.9 m | no drawing is public: measured from World Chase Tag's video, 687 readings in 12 frames from nine camera places, parts good to 5 to 10 cm ([`arena/make_wct2015.py`](../arena/make_wct2015.py)) |

Four more are grounds of other kinds: two of them open, where running and turning is all that counts, and one, the
RoboMaster Battlefield, made for no chase at all but for matches of ground robots that fire at each other:

| arena | `--arena` | what it is in the world | size | source |
|---|---|---|---|---|
| **Kabaddi court** | `kabaddi` | the men's court of standard-style kabaddi: open floor | 13 x 10 m | the International Kabaddi Federation's rules, as given in Wikipedia ([Wikipedia, 2026](REFERENCES.md#wikipedia2026)) ([`arena/kabaddi_court.xml`](../arena/kabaddi_court.xml)) |
| **Kho-kho field** | `khokho` | the playfield of the Kho Kho World Cup 2025: open floor and two posts | 22 x 16 m | the World Cup's rule book and its layout drawing ([Kho Kho World Cup India 2025, 2024](REFERENCES.md#khokho2024)) ([`arena/khokho_court.xml`](../arena/khokho_court.xml)) |
| **Parkour park** | `parkour` | a maker's example area of parkour equipment, Lappset's Parkour S: a climbing frame, a cube on its corner, monkey bars, vault rails, balance bars and balls | 13 x 10 m | the maker's data sheets for every size, the plan in its brochure for the places ([Lappset, no date](REFERENCES.md#lappset)) ([`arena/parkour_park.xml`](../arena/parkour_park.xml)) |
| **RoboMaster 2022 Battlefield** | `rmua2022` | the field of the RoboMaster 2022 University AI Challenge, built for matches of autonomous ground robots: nine fixed blocks 0.15 to 0.40 m high inside a wall 0.20 m high that carries a fence of 2 m | 8.08 x 4.48 m | the organizers' rules manual, chapter 2, with its dimensioned drawings, and the 3D model the manual links ([RoboMaster Organizing Committee, 2022](REFERENCES.md#robomaster2022)) ([`arena/make_rmua2022.py`](../arena/make_rmua2022.py)) |

Every video, drawing and page that the arenas were made from, with its owner and what was read from it: [the materials](MATERIALS.md). World Chase Tag's own
footage of its arenas: the 12 m Quad in
[WCT 4 - Best Chase Competition](https://www.youtube.com/watch?v=DYREcoSsHkc) ([World Chase Tag, 2020](REFERENCES.md#wct2020)), the garden arena of 2021 in
[BYFC - 1v1 Parkour Tag Finals](https://www.youtube.com/watch?v=hYAtiX-8p80) ([World Chase Tag, 2021](REFERENCES.md#wct2021)), the arena of 2017 in
[WCT 2 - Match 4](https://www.youtube.com/watch?v=D28gAjgfK3s) ([World Chase Tag, 2018c](REFERENCES.md#wct2018c)) and the
[WCT 2 - Best Chase Compilation](https://www.youtube.com/watch?v=JQD8VCk1YMY) ([World Chase Tag, 2017c](REFERENCES.md#wct2017c)), the arena of 2016 in the
[Chase Tag Championship Final: Evasion Compilation](https://www.youtube.com/watch?v=COJKU8s2pMw) ([World Chase Tag, 2017b](REFERENCES.md#wct2017b)) and, drawn as a plan
by World Chase Tag itself, in [Explanation of Team Chase-Off rules](https://www.youtube.com/watch?v=_xxfFsWpTuQ) ([World Chase Tag, 2016b](REFERENCES.md#wct2016)). For
the 8 m Quad the source is its licensee's drawing ([American Parkour, 2023](REFERENCES.md#apk2023)). The Quad of 2026: [WCT7 Open Semi-Final](https://www.youtube.com/watch?v=6evVY388P6k) ([World Chase Tag, 2026c](REFERENCES.md#wct2026c));
Meetup 13: [Parkour Tag - Meetup 13](https://www.youtube.com/watch?v=QiqztJM3mRA) ([World Chase Tag, 2016a](REFERENCES.md#wct2016m13)); the gym of 2015: [Ultimate Tag at The Chainstore](https://www.youtube.com/watch?v=59zZFmS4Jgw) ([World Chase Tag, 2015](REFERENCES.md#wct2015)).

**The 12 m Quad is in its fourth version.** Version 3, in which matches 1 and 2 were played, had the Sisters, the two
beams at the west edge, at 1.60 m and 0.8 to 1.1 m too far south: one reading on a drawing was wrong. Broadcast frames
of WCT 4 from three camera positions put their tops at 1.10 m. A robot 1.32 m tall cannot walk under the real ones, and
with them the Frontline and the structures at its ends close the south of the arena, the Starter Plate included, to a
robot that only walks, as they are built to: an athlete vaults the Frontline. So in version 4 the chaser starts on the
floor behind the Frontline, and the game is played on the floor north of it, one long way round the structures from the
court in the middle to the east side. Version 3 let the chaser walk from the Starter Plate round the west and under the
Sisters. Its files and every game played in it are kept and replay exactly (`--arena quad`), but they are games in an
arena that is not the real one ([`arena/README.md`](../arena/README.md)).

<p align="center">
  <img src="../media/arena_quad12.jpg" width="438" alt="The 12 m arena of World Chase Tag in a sports hall, seen from above its south-west corner: platforms, tables, long beams and tube frames inside clear walls, the Frontline's long line of beams across the south and the red Starter Plate outside it; at the west edge a blue robot and a red one stand at the two ends of a pair of low beams, the Sisters"> <img src="../media/arena_quad12_close.jpg" width="438" alt="The same moment from the ground at the west edge: a blue robot at the near end of a long beam whose board is level with its chest, a red robot at the far end, a second beam of the same height in the foreground and a ladder beside it">
</p>
<p align="center"><sub>WCT Quad, 12 x 12 m, version 4: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 1, at 4.40 s. The two long beams in the right picture are the Sisters, 1.10 m high.</sub></p>

<p align="center">
  <img src="../media/arena_wct2026.jpg" width="438" alt="World Chase Tag's 12 m arena as it stood at the championship of 2026, in a sports hall, seen from above its north-west corner: grey boards on black tube frames, platforms with orange, blue and red panels, a white floor inside a dark bank; a red robot runs after a blue one round the foot of a beam"> <img src="../media/arena_wct2026_close.jpg" width="438" alt="The same arena from the place of the event's camera at its north-west corner: a red robot runs after a blue one past a platform with orange panels under a tall frame of tubes">
</p>
<p align="center"><sub>WCT 7 Quad of 2026, 12.1 x 12.0 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 4, at 17.16 s and at 29.40 s. The right picture is taken from the place of the event's own camera at 128.5 s of the <a href="https://www.youtube.com/watch?v=6evVY388P6k&t=128">video</a>.</sub></p>

<p align="center">
  <img src="../media/arena_quad8.jpg" width="438" alt="World Chase Tag's 8 m arena in a sports hall, seen from above its north-west corner: two caged platforms and two frames of long boards joined into a ring by beams, clear walls round it, the red Starter Plate at the far edge; a blue robot runs along the west side towards the corner, a red one follows"> <img src="../media/arena_quad8_close.jpg" width="438" alt="The same moment from the ground at the north-west corner: the blue robot in front, the red one running up the way between the structures and the west wall, a caged platform with its plank on the left">
</p>
<p align="center"><sub>WCT 8 m Quad, 8.1 x 8.1 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 5, at 9.00 s.</sub></p>

<p align="center">
  <img src="../media/arena_wct2021.jpg" width="438" alt="The garden arena of World Chase Tag's Backyard Flight Club of 2021 on a lawn in a sports hall, seen from above its south-west corner: dark boards on black tubes, two square tables and two towers with a sloping board in the middle, a platform in a cage of tubes on either side of them, a row of beams with a hoop at each end across the south, a platform with a light steel frame in the south-west and two parallel boards in the west; at the west edge a red robot runs after a blue one"> <img src="../media/arena_wct2021_close.jpg" width="438" alt="The same moment from the place of the event's camera on its pole: the red robot runs up the west side past the platform in its cage of tubes, the blue one ahead of it, a board leading from the cage up to the west tower at the right">
</p>
<p align="center"><sub>WCT Backyard of 2021, 13.0 x 11.6 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 2, at 6.28 s. The right picture is taken from the place of the event's own camera, on its pole at 269.8 s of the <a href="https://www.youtube.com/watch?v=hYAtiX-8p80&t=269">video</a>.</sub></p>

<p align="center">
  <img src="../media/arena_flight2018.jpg" width="438" alt="The arena of the Blacklist Flight Club of 2018 in a sports hall, seen from above its south-west corner: two dark platforms in frames of galvanized tubes, two narrow boards joined into a T with a sloping board, two benches under a tall frame of tubes; a red robot runs after a blue one along the west side"> <img src="../media/arena_flight2018_close.jpg" width="438" alt="The same arena from low at its south-east corner, over the benches and through the tall frame: a red robot chases a blue one">
</p>
<p align="center"><sub>Blacklist Flight Club of 2018, 7.1 x 7.2 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 6 at 11.56 s and seed 5 at 12.44 s. The right picture is taken from the place of the event's own camera at 4.5 s of the <a href="https://www.youtube.com/watch?v=7OFLmqmeDPQ&t=4">video</a>.</sub></p>

<p align="center">
  <img src="../media/arena_wct2017.jpg" width="438" alt="The arena of World Chase Tag 2 of 2017 on a dark stage in a sports hall, seen from above its south-west corner: grey boards on galvanized tubes, a front line of three beams across the south with the Starter Plate before it, tables, two ramps, a high table with two posts in the middle and a caged platform at the back; a blue robot and a red one behind the front line's east half"> <img src="../media/arena_wct2017_close.jpg" width="438" alt="The same moment from the place of the event's camera behind the Starter Plate: the front line across the picture with its lower centre beam, a blue robot behind it and a red one at its east end, the high table and the other structures behind them">
</p>
<p align="center"><sub>WCT 2 arena of 2017, 12.4 x 12.4 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 2, at 10.00 s. The right picture is taken from the place of the camera that stood behind the Starter Plate at the event.</sub></p>

<p align="center">
  <img src="../media/arena_wct2016.jpg" width="438" alt="The arena of the first Chase Tag championship of 2016 in a sports hall, seen from above its south-west corner: dark boards on dark tubes, a front line of two beams with a low board between them across the south, two low tables, two towers with a sloping board and a platform with a yellow board behind them, two beams, a ramp and two platforms along the west, a beam with a ramp in the east; a red robot runs after a blue one in the middle"> <img src="../media/arena_wct2016_close.jpg" width="438" alt="The same moment from the place of the camera that stood high behind the start in 2016: the red robot runs between the front line and the two low tables towards the blue one, the two towers and the sloping board behind them">
</p>
<p align="center"><sub>WCT arena of 2016, 13.5 x 13.0 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 3, at 10.20 s. The right picture is taken from the place of the camera that stood high behind the start at the event.</sub></p>

<p align="center">
  <img src="../media/arena_meetup13.jpg" width="438" alt="The arena of World Chase Tag's Meetup 13 of 2016, seen from above its north side: black vault boxes with orange corners joined by single steel tubes, a six-sided box, benches, a low rail, a tractor's tyre before a grey wall, black columns, a black floor of rubber tiles; a red robot follows a blue one round the six-sided box"> <img src="../media/arena_meetup13_close.jpg" width="438" alt="The same arena from the place of the event's camera: a tube from box to box at the height of a robot's hip, a blue robot running beyond it, a red one on the right">
</p>
<p align="center"><sub>WCT Meetup 13 of 2016, 11.1 x 9.6 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 5, at 29.56 s, and seed 7, at 11.72 s, from the place of the event's camera at 15.4 s of the <a href="https://www.youtube.com/watch?v=QiqztJM3mRA&t=15">video</a>.</sub></p>

<p align="center">
  <img src="../media/arena_wct2015.jpg" width="438" alt="The gym in which World Chase Tag filmed Ultimate Tag in 2015, set into a sports hall and seen from above its south side: on the left an open dark floor with four vault boxes joined by bars, on the right pale blocks, a flight of stairs, decks and frames of tube; a blue robot runs away from a red one beside the boxes"> <img src="../media/arena_wct2015_close.jpg" width="438" alt="The same gym from lower down: a blue robot runs across the open floor, a red one comes round the boxes after it">
</p>
<p align="center"><sub>Chainstore of 2015, 20.8 x 11.9 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 3, at 22.12 s and at 24.16 s.</sub></p>

<p align="center">
  <img src="../media/arena_kabaddi.jpg" width="438" alt="The kabaddi court from above a corner: a blue court with orange lobbies and white lines, two robots running in its middle"> <img src="../media/arena_kabaddi_close.jpg" width="438" alt="The same moment from the court's edge: a blue robot runs towards the camera, a red one behind it">
</p>
<p align="center"><sub>Kabaddi court, 13 x 10 m: the cerebellum <code>walls-clean-s4</code> (red) chases <code>moves-robust-s2</code> (blue), the fixed rules on both sides, seed 2, at 22.68 s.</sub></p>

<p align="center">
  <img src="../media/arena_khokho.jpg" width="438" alt="The kho-kho field from above a corner: a blue field with yellow lanes and a white post at each end, two robots running across the lanes"> <img src="../media/arena_khokho_close.jpg" width="438" alt="The same moment from the field's side: a red robot chases a blue one over the lanes, a post behind them">
</p>
<p align="center"><sub>Kho-kho field, 22 x 16 m: the same two cerebellums, seed 1, at 6.04 s.</sub></p>

<p align="center">
  <img src="../media/arena_parkour.jpg" width="438" alt="The parkour park from above a corner: a yellow surface with white dots and dashes; an info sign and vault rails in front, a cube standing on its corner in the middle, monkey bars on curved supports behind it, a climbing frame of tubes and balls on the right, two robots between the cube and the frame"> <img src="../media/arena_parkour_close.jpg" width="438" alt="The same moment from the ground, from the other side: a blue robot runs past balance bars, a red one follows beside a grey ball, behind them the climbing frame with its two platforms, the cube on its corner at the right">
</p>
<p align="center"><sub>Parkour park, 13 x 10 m: the same two cerebellums, seed 5, at 7.60 s. Every picture is a recorded state, rendered as the film above; full size: <a href="../media">media/</a>.</sub></p>

<p align="center">
  <img src="../media/arena_rmua2022.jpg" width="438" alt="The RoboMaster 2022 Battlefield in a sports hall, seen from above its south-west corner: a grey field inside a low wall that carries a fence of posts and rails, nine grey blocks, squares painted on the floor in yellow, red and blue, an outpost on its stand in each corner; a red robot and a blue one between the blocks"> <img src="../media/arena_rmua2022_close.jpg" width="438" alt="The same moment from inside the field at its south side: the red robot in front on the left, the blue one beyond a block on the right, the fence and the stands behind them">
</p>
<p align="center"><sub>RoboMaster 2022 Battlefield, 8.08 x 4.48 m: the same two cerebellums, seed 2, at 5.44 s. The clear panels of its fence are not drawn.</sub></p>

The 8 m Quad is built to be vaulted: its boards and beams stand at about 1.15 m and close a ring, and a robot that
only walks stays outside it. There the chaser starts on the floor in front of the Starter Plate, and a game is a chase
along the floor round the ring's west and south, which ends blind: under the two trained cerebellums 47 to 55 of 64
chases end in a tag, against 32 to 41 in the 12 m Quad. The garden arena of 2021 looks open and, for a robot, is not:
bars and struts join its structures and close the ways that an athlete steps or slides through, so the lawn left to a
walking robot, 63 m2, is one long way round, 32 m from end to end; there 30 to 48 of 64 chases end in a tag. It is
measured from World Chase Tag's own 4K video, taken from every side, to centimetres
([`arena/README.md`](../arena/README.md#the-garden-arena-of-the-backyard-flight-club-2021)). The arena of 2017 is an open
one: each of its structures is something to go round, but its floor is one piece of 87 m2 and its front line can be
passed at both ends; there too 32 to 41 of 64 chases end in a tag. No drawing of it is public either: it is measured
from match videos taken from two places and is good to 0.1 to 0.3 m, not to centimetres
([`arena/README.md`](../arena/README.md#the-arena-of-world-chase-tag-2-2017)). The arena of 2016, its predecessor, is
measured the same way, with World Chase Tag's own plan of it as the guide
([`arena/README.md`](../arena/README.md#the-arena-of-the-first-championship-2016)): a larger floor, 116 m2 in one piece,
and again a front line to go round; there 20 to 31 of 64 chases end in a tag. The two courts are played as this
benchmark's chase, not by the rules of their sports, and in the parkour park nothing is climbed: the robots go round
its frames and under its monkey bars. The brains have met in version 4 of the 12 m Quad, and the Claude models before that
in version 3. The first three cerebellums have met in every arena, the fixed rules on both sides and each robot under its own, 48
games an arena. Wins are evaders caught as chaser and escapes as evader ([Scoring](SCORING.md)):

| arena: wins, own falls | `wct_walls_clean_s4` | `wct_moves_robust_s2` | Super Visual Mimic's released policy |
|---|---|---|---|
| WCT Quad | 23 of 32, 0 | 23 of 32, 1 | 2 of 32, 27 |
| WCT 8 m Quad | 24 of 32, 0 | 23 of 32, 2 | 1 of 32, 24 |
| WCT 7 Quad, 2026 | 23 of 32, 0 | 20 of 32, 5 | 5 of 32, 22 |
| WCT Backyard, 2021 | 22 of 32, 1 | 24 of 32, 0 | 2 of 32, 22 |
| WCT 2 arena, 2017 | 23 of 32, 0 | 17 of 32, 2 | 8 of 32, 14 |
| WCT arena, 2016 | 22 of 32, 0 | 20 of 32, 1 | 6 of 32, 11 |
| WCT Meetup 13, 2016 | 19 of 32, 1 | 23 of 32, 1 | 6 of 32, 19 |
| Chainstore, 2015 | 21 of 32, 0 | 24 of 32, 0 | 3 of 32, 17 |
| Kabaddi court | 22 of 32, 0 | 16 of 32, 3 | 10 of 32, 15 |
| Kho-kho field | 23 of 32, 1 | 19 of 32, 1 | 6 of 32, 12 |
| Parkour park | 25 of 32, 0 | 22 of 32, 1 | 1 of 32, 16 |
| RoboMaster 2022 Battlefield | 19 of 32, 1 | 20 of 32, 2 | 9 of 32, 14 |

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

## Arenas whose ground goes up and down

In the arenas above a robot runs round things. In these it runs up, down, over and through them, and in some it crawls. A number draws each one, so there are as many as there are numbers, and nobody can
have prepared for the next:

```bash
python arena/generate.py 117                                        # writes arena/generated/map_117.xml, or says why this number is no good
python benchmark/play.py --match search,rules --arena map_117 --seeds 2 --from-seed 7000 --out runs/hills
```

93 of them are here, in [`arena/generated/`](../arena/generated). An arena is 12 x 12 m and the same after half a turn, so that no side is better.

<p align="center">
  <img src="../media/levels_walled.jpg" width="290" alt="A walled town: the chaser crawls through one of the holes in the wall, the evader waits on a terrace">
  <img src="../media/levels_under.jpg" width="290" alt="A low passage: the chaser is under the wall on hands and knees, the evader turns to run">
  <img src="../media/levels_gates.jpg" width="290" alt="Gates on three terraces of a town: the chaser is still in one, the evader ducks away before the next">
</p>

| numbers | what they are |
|---|---|
| from 300 on | **a walled town**: such a town with a wall of 1.35 m through its middle, and in the wall two or four holes that are 1 m wide and 0.80 m high. Stairs, ledges, gates and low passages in one |
| from 200 on | **low passages**: a wall of 1.35 m from line to line with holes that are 1 m wide and 0.80 m high, or a bridge of 0.90 m with a stair at each end and the same holes under its middle. Who wants to the other half goes down on hands and knees, or runs round by the stairs. Before and behind them stands what the numbers below 100 have |
| from 100 on | **a town on a hillside**: sixteen terraces of 3 x 3 m between the floor and 0.90 m, no flat way anywhere. Neighbours one step apart are stepped onto; from 0.45 m on there is a stair at one place of the edge, and elsewhere one climbs up or drops off. Gates of 1.35 m stand on some, for a robot of 1.32 m |
| below 100 | **a middle row from line to line**, a ridge of 0.75 m, a wall with tunnels, or both: who wants to the other half goes over or through. Before and behind it stand stepped hills, decks with a stair or a ramp, blocks to climb, tunnels, waves and fields of uneven tiles |
| `levels` | the first of them, laid out by hand ([`arena/make_levels.py`](../arena/make_levels.py)): the arena of the second chase in the film at the top of the [front page](../README.md) |

The measures are those of things that people build: steps of 15 cm with treads of 30 cm, ramps of 15 to 20 degrees. The script writes an arena only if a robot can get from the start to
every place on which it can stand, and back.

**What changes in the game.** The rules are the same. A geom whose name begins with `up_` is ground, and the floor map knows its height. Stairs and ramps are floor: the driver takes every
robot over them, straight and without turning on them, and keeps off the edges. A ledge is a crossing: a robot climbs or drops off one only as high as its controller has shown in 24
trials ([`humanoid/ground.py`](../humanoid/ground.py), at least 9 of 10 done). The hips of a robot count from the ground around it, so that who lies on a deck for a moment while climbing onto it has not
fallen. A brain gets the parts of the ground and a map of its heights, and in every observation the height of what each robot stands on. In every other arena nothing has changed: their
recorded games come out again, state for state.

**On hands and knees.** A passage that is too low to walk through is marked in the arena's file by a site `low_x_...` or `low_y_...`, the box of its inside. A robot whose controller knows how to
crawl goes down before it, crawls through and gets up on the other side, which takes it six to eleven seconds; for the others it is a wall. Near its mouths nobody has fallen for being low. None of ours
was trained to crawl, but the planner of [SONIC](../policies/sonic/MODEL_CARD.md) has a mode for it. [`platforms_crawl`](../policies/platforms_crawl/MODEL_CARD.md) is a relay in one robot, `wct_platforms` on its feet and SONIC on its hands and knees:
`--match rules@platforms-crawl,search@platforms-crawl`. It is measured as the ledges are, under a roof of 0.80 m: 24 of 24 trials for the relay, 20 of 24 for SONIC alone, who does not always get up again and is therefore not sent through. What that is worth: in the sixteen walled towns here, the fixed rules steering both robots, a chaser that crawls touches the evader in 41 of the 123 chases that begin with the wall between them, and one on the same feet that cannot in none; they end 3.9 s sooner (95%: 2.6 to 5.2). In the maps with low passages (200 to 231) it is 101 of 123 and none where a wall stands between the two. Where a bridge does, there is a way over it by the stairs at its ends, and crawling pays all the same: 42 of 77 against 10, for on the way over the robot falls or leaves the area in 53, mostly on or beside those stairs.

**What ten cerebellums make of it.** `wct_platforms_sprint` and `heuristic_program` came later and have not made these trips; the first climbs and drops off 0.45 m, the second climbs 0.45 m and drops off 0.75 m. Each of the others made the same 96 trips between places drawn at random, eight in each of twelve towns (101 to 112), under the driver of the game:

| cerebellum | trips that got there | climbs | drops off | up and down a stair of five steps, of 24 trials |
|---|---|---|---|---|
| `wct_platforms` | 79 of 96 | 0.80 m | 0.60 m | 23 |
| `wct_platforms_getup` | 79 of 96 | 0.70 m | 0.60 m | 19 |
| `wct_walls_clean_s4` | 78 of 96 | 0.45 m | 0.30 m | 19 |
| `wct_moves_opponent` | 71 of 96 | 0.30 m | 0.45 m | 19 |
| Super Visual Mimic, released policy | 66 of 96 | – | – | 11 |
| `wct_moves_robust_s2` | 65 of 96 | 0.30 m | 0.60 m | 13 |
| PHP student | 46 of 96 | – | – | 14 |
| SONIC | 6 of 96 | – | – | 0 |
| GR00T decoupled | 5 of 96 | – | – | 0 |
| Holosoma FastSAC | 5 of 96 | – | – | 0 |

The seven with a depth camera got there 46 to 79 times, the three that are blind 5 to 6 times. None of ours has had a flight of stairs in its training. On flat floors one does not see the difference: SONIC, which is blind, stands fourth of ten in [the league](../LEADERBOARD.md#cerebellums).

**The league in these towns.** 17,280 chases between these ten cerebellums: the seven that see fall in 8 % to 19 % of theirs, the three that are blind in 57 % to 59 %. [The table](../LEADERBOARD.md#in-towns-on-a-hillside), and [what it says](RESULTS.md#stairs-ask-for-sight).
