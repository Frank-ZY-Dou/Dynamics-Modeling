# arena: the arenas in MuJoCo

How an arena is measured from its video, with the tools and a brief for an agent: [`measure/`](measure/README.md).

Every arena in this table is a real one, today's or a past event's, in its real measures as closely as its source gives them,
and each file says where its numbers come from. The others, with stairs, ledges and gates, are drawn by [`generate.py`](generate.py) from a number,
into [`generated/`](generated): [what they are and how a robot uses them](../docs/ARENAS.md#arenas-whose-ground-goes-up-and-down).

| arena | files | what it is in the world |
|---|---|---|
| WCT Quad | `wct_quad_v4.xml`, `wct_quad_v4_walls.xml` | the competition arena of World Chase Tag, 12 x 12 m, full of structures (version 4; version 3 is `wct_quad.xml`) |
| WCT 7 Quad, 2026 | `wct_2026.xml`, `wct_2026_walls.xml` | the same arena as it stood at the world championship of June 2026, 12.1 x 12.0 m inside its bank, measured from the broadcast |
| WCT 8 m Quad | `wct_quad8.xml`, `wct_quad8_walls.xml` | World Chase Tag's small arena, the Compact Quad, 8.1 x 8.1 m, a ring of structures |
| WCT Backyard, 2021 | `wct_2021.xml`, `wct_2021_walls.xml` | the garden arena of World Chase Tag's Backyard Flight Club, 13.0 x 11.6 m, the 12 m Quad's kit in a layout of its own, measured from the event's 4K video |
| Blacklist Flight Club, 2018 | `flight2018.xml`, `flight2018_walls.xml` | the arena of World Chase Tag's event in a shopping centre in Noisy-le-Grand near Paris, 7.1 x 7.2 m, measured from two recordings, one from the side and one from above |
| WCT 2 arena, 2017 | `wct_2017.xml`, `wct_2017_walls.xml` | the arena of World Chase Tag's second championship (York Hall, London), 12.4 x 12.4 m, measured from its match videos |
| WCT arena, 2016 | `wct_2016.xml`, `wct_2016_walls.xml` | the arena of the first Chase Tag championship (Trinity Buoy Wharf, London), 13.5 x 13.0 m, measured from its videos with World Chase Tag's own plan as the guide |
| WCT Meetup 13, 2016 | `wct_meetup13.xml`, `wct_meetup13_walls.xml` | the arena of World Chase Tag's Meetup 13 (The Chainstore, London), 11.1 x 9.6 m, boxes joined by tubes, measured from the video of the day |
| Chainstore, 2015 | `wct_2015.xml`, `wct_2015_walls.xml` | the gym in which World Chase Tag filmed Ultimate Tag in 2015, 20.8 x 11.9 m, measured from its video |
| Kabaddi court | `kabaddi_court.xml`, `kabaddi_court_walls.xml` | the men's court of standard-style kabaddi, 13 x 10 m, open floor |
| Kho-kho field | `khokho_court.xml`, `khokho_court_walls.xml` | the playfield of the Kho Kho World Cup 2025, 22 x 16 m, two posts |
| Parkour park | `parkour_park.xml`, `parkour_park_walls.xml` | a maker's example area of parkour equipment, Lappset's Parkour S, 13 x 10 m, tube frames |
| RoboMaster 2022 Battlefield | `rmua_2022.xml`, `rmua_2022_walls.xml` | the field of the RoboMaster 2022 University AI Challenge, 8.08 x 4.48 m, nine fixed blocks inside a low wall with a fence on it |

The two courts are played as this benchmark's chase, not by the rules of their sports, and in the parkour park
nothing is climbed. What a game needs of an arena file, so that another can be added: the floor plane `floor`; the
lines `line_north`, `line_south`, `line_east` and `line_west` on the boundary of its competition area, from which the
game reads the area's size; the site `spawn_chaser`, where the chaser starts facing north, and sites
`evader_start_0`, `_1` and so on, where an evader may start; structures as boxes, capsules and balls with the contact
settings of `wct_quad.xml`, all in geom group 0, which is what a robot's depth camera sees; paint (lines, lanes, a
mat's colour) as boxes or discs without collision in group 2; and beside it a `_walls` file that includes it and adds
the body `walls`, 1 m beyond the lines. The floor map takes a box as large as its bounding box along the world's
axes, so a board that is turned is better written as several small boxes; `parkour_park.xml` shows how such a panel
is still drawn as one piece.

## The WCT Quad

`wct_quad_v4.xml` is a metric model of the standard World Chase Tag arena, version 4: a 12 x 12 m competition area (the
official line at x, y = ±6.05 m), 18 structures of boards on 48 mm tubes, closed platforms and frames, all with real
collision, and the Starter Plate south of the line. Frame: the origin at the centre of the area, x east, y north, z up,
metres. Every element carries a comment with the source of its numbers.

| file | contents |
|---|---|
| `wct_quad_v4.xml` | the arena, version 4: where a game is played (`--arena quad12`) |
| `wct_quad_v4_walls.xml` | the same with four walls 2 m high, 1.0 m beyond the official line, that keep the robots in; touching them is no fault |
| `wct_quad.xml`, `wct_quad_walls.xml` | version 3 (`--arena quad`), superseded and unchanged: every game recorded in it names it and replays in it. Matches 1 and 2 were played in it |
| `check_arena.py` | static check of either version, standard library only: footprint, heights, board thickness, names, start sites |
| `verify_arena.py` | acceptance of version 3: the static check, loading in MuJoCo, probe drops, and pictures (needs matplotlib) |

The numbers come from the published specification (12 x 12 m area, 12.1 m equipment envelope, tallest obstacle
1.85 m, 18 mm boards), from a top-view drawing for the layout and scale, from an oblique drawing (both are
[Chase Alphen's](../docs/MATERIALS.md)) through a pinhole
camera fitted to 107 corners and feet (median miss 1.4 px) for the heights, and, for the Sisters, from three broadcast
frames of WCT 4. Heights are good to about 5 %, positions to about 0.2 m; what no picture shows (the far sides of
closed boxes, the spacing of posts) is estimated and marked so. The drawings and the broadcast frames belong to others
and are not included.

```bash
python arena/check_arena.py arena/wct_quad_v4.xml    # prints STATIC CHECK: PASS; without a file: version 3
```

**What version 4 corrects: the Sisters.** Version 3 has the two beams of the Sisters, at the west edge, with their tops
at 1.60 m, at y -0.46..-0.15 and -1.69..-1.37. Of the two feet read for them on the oblique drawing one belongs to
something else, and the fit raised and moved the beams to meet it; the file's own note says that the top view has them
0.75 m further north. Three broadcast frames of WCT 4, taken from three camera positions and fitted together (cameras
held by the Frontline, the Left Tray, its plank and the Left Table; 67 readings, median miss 6 pixels), put both tops
at 1.10 m (1.09 and 1.11, each good to 0.02 in the fit) and the beams at y -0.90..-0.54 and 0.60..0.94, with a ladder
about 2 m high at their east end. Put back into the oblique drawing, beams at that place and height lie within 2 to 7
pixels of what was read there. Version 4 has them so, with the ladder at the specification's 1.85 m.

**What follows for a robot that only walks.** A robot 1.32 m tall walks under beams at 1.60 m and not under beams at
1.10 m. With the Sisters as they are, the Frontline, the Lazy Boy and the Sisters at its west and the Right Tray, the
Ridge and the Bench at its east close the south of the arena all the way across, as the arena is built to: an athlete
starts on the Starter Plate and vaults the Frontline. The floor a walking robot can stand on is then in two pieces,
42.5 m2 north of that line and 27.6 m2 south of it, with no way between them on foot. In version 3 it is one piece of
73.5 m2: the chaser walks from the Starter Plate round the west, under the Sisters, into the arena, and a robot's
centre passed where a real Sister stands in 20 of the 48 games of match 1, 24 of 48 of match 2, 36 of 48 of the
cerebellums' round robin and 8 of 16 of the camera track. Those records stay as they are and replay in version 3.

So in version 4 the chaser starts on the floor behind the Frontline's centre, where an athlete lands, and the evader
at one of eight places 6 to 21 m from it on foot. The floor north of the Frontline is one long way: from the court in
the middle out to the west, north round the Tilted Cube, east along the north line and down the east side, 44 m from
end to end. Its eastern 14 m2 hang on two tight places: the way leads under the Mountain, the one structure a robot
of 1.32 m still walks under (its beams are at 1.52 m here; the same frames give 1.64 m, good to about 0.15 m), and
through a gap of 0.72 m beside the Loading Bay. No evader starts in the east, which no chaser reaches in time.

The same frames say how good the rest of the model is: drawn into them, the other structures lie within about 0.2 m
of the real ones; the tables and the Lazy Boy are 5 to 13 % larger than on the licensee's drawing of the 12 m arena,
where each is a standard 1.22 m sheet square. What a single event adds is not modelled (at WCT 4: a plank from the
Sisters' ladder to the Left Tray, a beam north of the Lazy Boy, a larger Starter Plate), nor is the banked border.

## The WCT 8 m Quad

`wct_quad8.xml` is World Chase Tag's small arena, the "Compact Quad": 8.1 x 8.1 m over all, of which the floor inside
the banked border is 7.2 m square. Two caged platforms (the Tilted Cube in the north-west, the Loading Bay in the
south-east) and two frames of two long boards each stand in a ring and are joined by four beams; a plank reaches from
each platform over the border, and the Starter Plate stands outside the south edge: 17 boards and 83 tubes.

| file | contents |
|---|---|
| `wct_quad8.xml` | the arena |
| `wct_quad8_walls.xml` | the same with four walls 2 m high, 1.0 m beyond its outer square |
| `make_quad8.py` | writes both files from what was read off the drawing, and holds every reading; standard library only |

World Chase Tag gives the size (8.1 x 8.1 m, obstacles 1.85 m high, 18 mm boards) and no drawing. The layout is from
the one public drawing of this arena, the top view "8m QUAD Clearance" that its licensee for the Americas shows. It
is a rendered picture seen from above the arena's middle, so a thing's top lies farther from the middle than its
foot: that displacement is taken out of every position, and it gives the height of the boards and beams (1.15 m, good
to about 0.15 m). The heights of the two platforms and of their cages are those of the same modules in the 12 m
arena. The drawing belongs to its maker and is not included.

The arena is built to be vaulted, and to a robot that only walks it is nearly closed: the boards and beams close a
ring that a robot 1.32 m tall neither passes under nor climbs, and the two planks close the way round it. The floor
such a robot can stand on is in four pieces. Games are played on the largest, 16.9 m2 round the west, the south and
the south-east: the chaser starts on the floor in front of the Starter Plate, the evader on the west side. Two things
are not as in the hall. The banked border is not modelled and its 0.45 m count as flat floor; with it no piece would
be larger than 5.5 m2. And the south-east end of that floor is blind and 5 m from the chaser, so no evader starts
there. Of the crossings tried (`data/*/quad8/doors.json`) none is sure enough for a game, which asks for 9 in 10 with
at most 1 fall in 20: the best were 21 of 24 over a plank at 0.60 m (`moves-robust-s2`, no fall) and 21 of 24 over a
board at 1.15 m (`walls-clean-s4`, three falls).

```bash
python arena/make_quad8.py --check     # the two files are what the script writes
```

## The Quad of World Chase Tag 7 (2026)

`wct_2026.xml` is the 12 m Quad as it stood at World Chase Tag's world championship WCT 7, near Paris in June 2026: grey boards on black tubes, a white
floor, and round it the sloping bank with the banners. It is not a new version of `wct_quad_v4.xml` but another occasion: version 4 is drawn after two
drawings of an installed arena, this one is measured in the broadcast of one match.

| file | contents |
|---|---|
| `wct_2026.xml` | the arena (`--arena wct2026`) |
| `wct_2026_walls.xml` | the same with four walls 2 m high, 1.0 m beyond where the floor is taken to end |
| `make_wct2026.py` | writes both files from the fit's numbers; standard library only |
| `measure/wct2026_readings.py`, `measure/wct2026_readings.fit.json` | the readings, and the fit: every number of the arena and of the cameras with its formal error |

The source is [WCT7 Open Semi-Final](https://www.youtube.com/watch?v=6evVY388P6k) ([World Chase Tag, 2026c](../docs/REFERENCES.md#wct2026c)), 1920 x 1080. 3,043 readings in 22 frames, ten from a
high camera that moves and zooms, two from behind the Starter Plate and ten from a man's height on the other three sides, are fitted together: 360 were read by eye, the others
proposed by a program near the place that the fit foretold ([`measure/find.py`](measure/find.py)) and checked.

| how good | |
|---|---|
| the readings | boards 1.0 cm in the median, nine of ten within 2.3 cm; tubes 0.4 cm, nine of ten within 1.3 cm |
| two frames that the fit never saw | foretold to 1.5 and 2.1 cm (median), each point without itself; at worst 15 cm, at things 12 m away at the picture's rim |
| the scale | one length, the floor inside the bank, 12.10 m from west to east; its other side then comes out 12.04 m. A platform is 1.22 m wide, a standard sheet, the two middle tables 1.07 m as in 2021, the Ridge 2.17 x 0.33 m (drawn 2.19 x 0.33). The front line's boards come out 2 to 6 % shorter than drawn: the scale is good to about 3 % |

**Board for board it is version 4, but not in its measures.** The middles of the boards lie 25 cm from those of version 4 (median; 62 cm at most), their heights differ by
-12 to +21 cm: the towers stand 1.73 m high (1.52 there), the Bench 1.30 m (1.10), the Sisters 0.99 m (1.10). The cages stand 2.0 m high, more than the specification's 1.85 m.
New are a plank from the east table to the Sled, a mast on that table, a rail and a strut at the Lazy Boy, and two rails along the east side of the east tower.

**For a robot that only walks** those two rails, 0.78 and 1.03 m high and read from three sides, decide: in version 4 the way to the east leads under the east tower, here it is closed.
The floor that the chaser reaches is 27.9 m2 in one piece, against 42.5 m2: the middle, out between the T-shaped table and the west table to the west side, north round the
Tilted Cube, under the west tower (1.66 m) to the floor between the towers. The north-east and the east, 12.0 m2, are closed to it, and the south, behind the front line,
is three pieces. The bank is solid: it ends the floor. The evader starts at one of eight places 5 to 16 m away on foot. Of the crossings tried (`data/*/wct2026/doors.json`) `platforms` makes three of 16 surely enough for a game, `platforms-getup` three of 17, `platforms-sprint` seven of 25, `moves-opponent` one of 11, and no other of the twelve cerebellums any.

What was seen from one place only, or is estimated, is marked in the generator: the bank's width and height (0.38 m, good to 0.1), the legs at the front line's outer ends, the Bench's
inner end, the ramp's support. Not modelled: the fittings, the prints on the sheets, what stands outside the bank. Whether the rails on the east tower stood there in other years
is not known: this is one match of one event.

## The garden arena of the Backyard Flight Club (2021)

`wct_2021.xml` is the arena of World Chase Tag's Backyard Flight Club: the 12 m Quad's kit, dark boards on black
scaffold tubes with clamp fittings, set up in a garden in 2021 in a layout of its own. In the middle two square tables
are joined by a board; behind them stand two towers, a rail from each down to a table and, on the two rails, a sloping
board. A platform stands in a cage of tubes on either side, a board leads from the west cage up to the west tower and
another from the east tower down to the east. Along the hedge in the south runs a row of three beams with a hoop at
each end; from it a board leads up to a table in the south-west, and in the south-east a high beam with a ladder of
rails under it, a low platform, a short high board and a second table close the corner. Two parallel boards with a tall
frame across their ends stand in the west.

| file | contents |
|---|---|
| `wct_2021.xml` | the arena (`--arena wct2021`) |
| `wct_2021_walls.xml` | the same with four walls 2 m high, 1.0 m beyond where the floor is taken to end |
| `make_wct2021.py` | writes both files from the fit's numbers; standard library only |
| `measure/wct2021_readings.py` | the readings: which second of the video, which pixel shows which corner or joint |
| `measure/wct2021_readings.fit.json` | the fit: every number of the arena and of the cameras, with its formal error |
| `measure/views.py` | the fit itself: cameras, boards and tubes as named numbers, least squares on the pixels; numpy only |

**No drawing of it is public; it is measured from the event's video**,
[BYFC - 1v1 Parkour Tag Finals](https://www.youtube.com/watch?v=hYAtiX-8p80) ([World Chase Tag, 2021](../docs/REFERENCES.md#wct2021)) on World Chase Tag's channel, at
3840 x 2160. That footage is far better to measure from than that of 2016 and 2017: a small camera on a pole follows
the players a good 3 m above the ground, on every side of the arena, and a camera on a stand films along the ground. 748
pixels in 23 frames are fitted together, 25 boards with their turns, the tubes and every camera at once.

```bash
python arena/measure/views.py arena/measure/wct2021_readings.py   # the fit again, about a minute
python arena/make_wct2021.py --check                              # the two files are what the generator writes
```

| how good | |
|---|---|
| the readings | median miss 9.5 of 3840 pixels, 2 cm at the thing; nine of ten within 6 cm |
| two frames that the fit never saw | each corner or joint foretold from the frame's others: 2.6 cm in one frame, 5.9 cm in the other (median); at worst 17 cm, at a corner of the west cage |
| the cameras, each fitted alone | the one on the stand within 0.35 m of one place in all six frames; the one on the pole 3.2 to 3.4 m above the ground in 15 of 16 |
| parts built alike, read apart | the cages' four high posts 1.88 to 1.90 m; the four middle rails of the west cage 0.93 or 0.94 m; the hoops at the two ends of the row 1.77 and 1.79 m |
| the scale | one length is taken from outside the pictures, the square tables' 1.07 m; the kit's other parts then come out as the Quad's drawings give them: towers 2.18 x 0.33 m, 1.61 m high (the ridge 2.19 x 0.33, 1.62), tables 1.30 x 0.67 and 1.33 x 0.65 m, 0.81 and 0.84 m high (1.28 x 0.70, 0.81) |

So boards are good to 2 or 3 cm and tubes to about 5 cm. The boards stand turned by up to 11 degrees, as they did.
What was read from one direction only, or is not in view and estimated, is marked in the generator: the foot of the
west strut, one brace, where the floor ends. Not modelled: the fittings, low bars between a part's own legs, the prints
on the sheets, the slope of the lawn, the garden. No line marked where the arena ended: the file takes the floor as
13.0 x 11.6 m, a rectangle round the structures, and draws no line there. The frames are World Chase Tag's and are not
in this folder.

**For a robot that only walks** nearly every structure is something to go round: the boards are lower than the robot is
tall but for the caps of the towers and of the high beam, and the bars and struts between the structures, at knee to chest
height, close ways that an athlete steps or slides through. The floor its centre can be on is one piece of 63.2 m2,
a long way round: from the lawn in the south past the west table, up the west side, along the north and down to the
east edge, 32 m from end to end, with one way in under the west tower to the lawn between the two. The corners in the
south-west and south-east, 6.7 and 6.2 m2, are closed to it. The chaser starts on the open lawn in the south, the
evader at one of eight places 5 to 26 m away on foot.
Of the crossings tried (`data/*/wct2021/doors.json`) `moves-robust-s2` makes one surely enough for a game, over the west
one of the two square tables from the west (22 of 24), and `walls-clean-s4` none; of the others they make four and two at
least half the time.

## The Blacklist Flight Club (2018)

`flight2018.xml` is the arena that World Chase Tag and BlackList Parkour put up in a shopping centre in Noisy-le-Grand near Paris in March 2018: two dark platforms at opposite
ends of the floor, a T of two boards, a second T with a sloping arm and a beam behind it, a narrow beam, and three tube frames, the tallest 2.1 m high over two benches.

| file | what |
|---|---|
| `flight2018.xml` | the arena (`--arena flight2018`) |
| `flight2018_walls.xml` | the same with transparent walls 1 m beyond the lines |
| `make_flight2018.py` | writes both files from the fit's numbers; standard library only |
| `verify_flight2018.py` | loads both files in MuJoCo and compares them with the fit, follows what carries what down to the floor, and checks the starts |
| `measure/flight2018_readings.py`, `measure/flight2018_readings.fit.json` | the readings and the fit; [how it was measured](measure/flight2018.md) |
| `measure/flight2018_second.json` | the second measurement |

**No drawing of it is public; it is measured from two recordings, and twice.** Zhengming Yu read 256 pixels in ten frames, four of World Chase Tag's
[Volume 2](https://www.youtube.com/watch?v=7OFLmqmeDPQ) ([World Chase Tag, 2018d](../docs/REFERENCES.md#wct2018d)), filmed from beside the south-east corner, and six of a
[television report](https://www.youtube.com/watch?v=Tjr6Ow0-TDg) that BlackList Parkour has online ([2018](../docs/REFERENCES.md#blacklist2018)), filmed from above. Before that was known the
arena had been measured here from the first recording alone. The two agree but for their scale, and the arena file takes from each what it knows better.
The red bands on the floor and the dark plate in their middle are the shopping centre's own, painted as the second measurement has them; the robots do not see paint.

```bash
python arena/measure/views.py arena/measure/flight2018_readings.py   # the fit again
python -I -B arena/make_flight2018.py --check                        # the two files are what the generator writes
python arena/verify_flight2018.py                                    # and they are what was measured
```

| how good | |
|---|---|
| the two measurements, made apart | with one scale for both, 31 corners and joints lie 6 cm apart in plan (median; 20 at most) and 3 cm in height (7 at most) |
| four frames that the fit never saw | each point foretold from the frame's others: 3.4, 4.7, 2.8 and 4.8 cm (medians), 20 cm at worst |
| the scale | the tubes' 48.3 mm, over 467 widths good to 1 %; the platforms, high boards and frames then come out at the heights of World Chase Tag's kit |

**Left out**: three braces that run from the frames to the floor beside the line (`BRACES` in the generator builds them), the start plate, which stands outside the east line, the banners, the
clamps and feet, the lights and the spectators. Athletes step over the braces. A robot that can only walk could not go round the arena with them: its floor would be pieces of 9.5, 5.9 and 2.8 m2.

**For a robot that only walks** the floor is a ring of 19.9 m2 round the structures, with a short dead end on each side. The middle and the floor under the two high boards are closed by boards and
rails at 0.5 to 1.2 m. The chaser starts in the east beside the line, where the event's start plate stood outside it, facing north; the evader at one of eight places 5 to 16 m away on foot. Of the crossings tried (`data/*/flight2018/doors.json`) none is sure enough for a game, under any of the twelve cerebellums.

## The arena of World Chase Tag 2 (2017)

`wct_2017.xml` is the arena World Chase Tag built for its second championship, at York Hall in London in July 2017:
painted boards on galvanized scaffold tubes on a stage, a floor of about 12.4 x 12.4 m inside a banked border. It is
not today's Quad. A front line of three beams lies across the south; behind it stand tables, two ramps and long beams
by the sides; in the middle two low tables are joined by a plank, and over the plank stands a high table with two
posts of 2 m; in the north are a platform with a rail, more beams, an L of two long boards and a caged platform.

| file | contents |
|---|---|
| `wct_2017.xml` | the arena (`--arena wct2017`) |
| `wct_2017_walls.xml` | the same with four walls 2 m high, 1.0 m beyond the lines |
| `make_wct2017.py` | writes both files from the fitted numbers, and says of each how it was got; standard library only |
| `measure/wct2017_readings.py` | the 262 readings: which video, which second, which pixel shows which corner |
| `measure/views.py` | the fit: cameras and the arena's coordinates as named numbers, least squares on the pixels; numpy only |

**No drawing of this arena is public.** It is measured from World Chase Tag's own videos of the event: pixels read one
by one in seven frames from two camera positions, the camera behind the Starter Plate and a high camera on the north
side, fitted together. A point seen from both positions is fixed in all three directions; a point seen from one is
fixed only if its foot on the floor is in view too. The generator marks every part accordingly:

| mark | what it means | how good |
|---|---|---|
| FIT | fitted from both camera positions, or from one with the part's feet on the floor in view | about 0.1 m near the front line, 0.2 to 0.3 m in the north |
| ONE | seen from one camera position only; its height taken from the parts beside it | the plan as above, the height a guess |
| EST | in view in no frame used: the north ends of the two long boards, the depth of the high table | a guess |

```bash
python arena/measure/views.py arena/measure/wct2017_readings.py   # the fit again: 262 readings, median miss 4 pixels
python arena/make_wct2017.py --check                              # the files are what the generator writes, its numbers the fit's
```

The scale hangs on one length from outside the pictures: the west beam of the front line is taken as one 8 ft board,
2.44 m. With it the east beam comes out 2.43 m and a short beam 1.23 m, a 4 ft board, which is what such an arena is
built of. The finished model was drawn back into a frame the fit had not used (the camera behind the plate turned to
the west side) and lies on the structures there; one pole's foot was 0.4 m off and is corrected from that frame.
The frames themselves are World Chase Tag's and are not in this folder; the readings name the video and the second
of each: [WCT 2 - Match 2](https://www.youtube.com/watch?v=B7enw5abAxQ),
[Match 3](https://www.youtube.com/watch?v=NNWmfR43i_A), [Match 4](https://www.youtube.com/watch?v=D28gAjgfK3s) and the
[Best Chase Compilation](https://www.youtube.com/watch?v=JQD8VCk1YMY)
([World Chase Tag, 2018a](../docs/REFERENCES.md#wct2018a), [2018b](../docs/REFERENCES.md#wct2018b), [2018c](../docs/REFERENCES.md#wct2018c), [2017c](../docs/REFERENCES.md#wct2017c)). One frame of the compilation shows the arena
on another day, without the high table and with one more table near the front line: only what the match frames
confirm is taken from it. Not modelled: the banked border (the floor is flat to the lines, which are where the border
begins), banners, the sandbags under the tables, and the plank that lay on the west one of the two long rails from the
high posts. The colours are those of the event's footage, boards that look light under the stage's lights; in footage
of the qualifiers, in another hall, the same boards look dark.

**For a robot that only walks** every structure here is something to go round: all boards but the high table's are
lower than the robot is tall, and that one stands over the plank. The floor its centre can be on is one piece of
86.6 m2 that reaches all four sides and passes the front line at both ends; three pockets of 2.7, 1.2 and 0.4 m2 are
closed to it (between the two long boards of the north, between the two west beams, beside the plank). The chaser
starts on the floor in front of the Starter Plate, the evader at one of eight places 7 to 23 m away on foot.
Of the crossings tried (`data/*/wct2017/doors.json`) `moves-robust-s2` makes three surely enough for a game (the table
behind the front line from the south, the bench from the south, the platform with the rail from the east) and
`walls-clean-s4` two (that table from the east, and past the short beam at the front line's east end from the north).
Two of these five, looked at again on 24 December 2026, are no crossings: at the bench (`bench_top` from the south) and at the
short beam (`fl_x_top` from the north) the robot comes out beyond the platform, but it went past beside it. The measurement
asked only where the robot came out, not whether it was on top. The other 15 crossings proven in the five arenas do lead
over their platforms, with the pelvis 0.75 m above the deck. The data stay as they were, because the recorded games were
played with them.

## The arena of the first championship (2016)

`wct_2016.xml` is the arena of the first Chase Tag championship, "The Storror Chase Off", at Trinity Buoy Wharf in
London on 18 December 2016: dark boards on dark tubes with light clamp fittings, on the concrete floor of a hall. It
is the predecessor of the arena of 2017. A front line of two beams, with a low board hanging between them, lies across
the south; in the middle two low tables are joined by a bar, and behind them stand two towers, a rail from each down
to a table and, on the two rails, a sloping board; in the north-east is a platform with a rail on each side, on the
east side a beam with a ramp down to the south, on the west side two beams, a ramp, a low platform and the platform
of the north-west with its rails.

| file | contents |
|---|---|
| `wct_2016.xml` | the arena (`--arena wct2016`) |
| `wct_2016_walls.xml` | the same with four walls 2 m high, 1.0 m beyond where the floor is taken to end |
| `make_wct2016.py` | writes both files from the fitted numbers, and says of each how it was got; standard library only |
| `measure/wct2016_readings.py` | the 175 readings: which video, which second, which pixel shows which corner; 120 of them fit the cameras, 55 are placed with the cameras held |
| `measure/views.py` | the fit: cameras and the arena's coordinates as named numbers, least squares on the pixels; numpy only |

**World Chase Tag drew this arena itself**, as a plan without measures, in
[Explanation of Team Chase-Off rules](https://www.youtube.com/watch?v=_xxfFsWpTuQ) ([World Chase Tag, 2016b](../docs/REFERENCES.md#wct2016)). That drawing says
what stands where; every part of it is in the file but one beam in the south-east, which the footage of the event does
not show. The measures come from the footage: pixels read one by one in seven frames from four camera places, the camera
high behind the start (four frames, at different turns and zooms), a hand-held camera low in the south-west, another
low in the south-east, and a long lens in the south-west corner that looks across the arena, fitted together. The
generator marks every part:

| mark | what it means | how good |
|---|---|---|
| FIT | fitted from at least two camera places: the low tables, the sloping board, the towers, the platform with the yellow board and its rails, the rail of the north-west, the east beam with its ramp and its rail | about 0.1 m from west to east, 0.2 to 0.3 m from south to north |
| ONE | placed from the high camera alone, by its feet on the floor or a height read over a foot: the front line, the beams and the ramp of the west side, the platforms of the south-west and north-west | the same where feet are in view; two heights are taken from the parts beside them |
| EST | in view in no frame used: the Starter Plate (placed and sized as measured in 2017), the west ends of three boards, the tall frame of the north-west, three brace poles, where the floor ends | a guess |

```bash
python arena/measure/views.py arena/measure/wct2016_readings.py   # the fit again: 120 readings, median miss 5.5 pixels; then 55 placed
python arena/make_wct2016.py --check                              # the two files are what the generator writes
```

**What carries the depth.** The high camera looks through a long lens from 11 m away, and alone it cannot tell
distance: fitted without the others it can stand anywhere from 9 to 21 m off, with a median miss under three pixels. The three other
cameras settle it. One check uses no reading at all: a sponsor's print lying flat on a table is foreshortened by the
angle of view, and its true proportions are on the videos' end card; it gives 15.2 +- 1 degrees at the low tables,
the fit 14.1. So distances from south to north are the weaker ones here. How much a single camera can mislead showed
on the east side: placed from the high camera alone, by a post's foot read below it, the east beam stood 0.4 m too far
north and 8 cm too low, its ramp was 0.4 m too long and a rail was missing; the side view corrected all three.
The west side has had a second look only from very near (an eighth frame, not in the fit), which does not contradict
it and cannot test it.

The scale hangs on one length from outside the pictures: the low tables are taken 1.05 m wide, as the low tables of
the same kit measured in the arena of 2017. With it the two long beams whose ends are both in view come out 2.26 and
2.25 m (2.21 to 2.26 m in 2017) and the rails 1.20 to 1.25 m (1.17 to 1.20 m). A man walking in the middle comes out
1.88 m, so the scale may be a few per cent large. The finished model was drawn back into the seven frames and into an
eighth that the fit had not used, and lies on the structures there. The frames themselves are World Chase Tag's and
are not in this folder; the readings name the video and the second of each:
[Chase Tag Championship Final: Evasion Compilation](https://www.youtube.com/watch?v=COJKU8s2pMw) and
[Chase Tag Championships - Highlights 2](https://www.youtube.com/watch?v=syj1OCHD7jc) ([World Chase Tag, 2017b](../docs/REFERENCES.md#wct2017b), [2017a](../docs/REFERENCES.md#wct2017a)). Not modelled: the fittings, the
sandbags under the tables, the hall. No line marked where the arena ended: the file takes the floor as 13.5 x 13.0 m,
a rectangle close round the outermost structures, as World Chase Tag's drawing frames the arena, and draws no line
there.

**For a robot that only walks** every structure here is something to go round: all boards are lower than the robot is
tall but the caps of the two towers. The floor its centre can be on is one piece of 116.2 m2 that reaches all four
sides and passes the front line at both ends; one pocket of 1.1 m2 is closed to it (between the two low tables, under
the sloping board). On the east side a rail from the east beam to a post closes the gap between that beam and the
front line. The chaser starts on the floor in front of the Starter Plate, the evader at one of eight places 7 to 25 m
away on foot.
Of the crossings tried (`data/*/wct2016/doors.json`) `moves-robust-s2` makes five surely enough for a game (the east low
table from the east and from the south, the west low table from the south, the platform of the north-west from the
south, the platform with the yellow board from the north) and `walls-clean-s4` one (the low platform of the
south-west from the east).

## The arena of Meetup 13 (2016)

`wct_meetup13.xml` is the arena of a World Chase Tag meetup on 12 March 2016 in the gym of Parkour Generations at The Chainstore, London: 11.1 x 9.6 m of black rubber
tiles. Five vault boxes with orange corners, 0.6 to 1.0 m high, are joined by single steel tubes; between them stand a six-sided box, a big dark box, a plain wooden one, two
benches and a low rail on two legs; a tractor's tyre, 1.85 m high, leans at the wall of white containers that closes the south.

| file | contents |
|---|---|
| `wct_meetup13.xml` | the arena (`--arena meetup13`) |
| `wct_meetup13_walls.xml` | the same with four walls 2 m high, 1.0 m beyond where the floor is taken to end |
| `make_meetup13.py` | writes both files from the fit's numbers; standard library only |
| `measure/meetup13_readings.py`, `measure/meetup13_readings.fit.json` | the readings, and the fit: every number of the arena and of the cameras with its formal error |

The source is [Parkour Tag - Meetup 13](https://www.youtube.com/watch?v=QiqztJM3mRA) ([World Chase Tag, 2016a](../docs/REFERENCES.md#wct2016m13)), 1920 x 1080: one action camera carried through the
arena, so there are as many camera places as frames, 29. Its wide lens bends straight lines by up to 88 pixels; the fit has the lens in it. 574 readings of corners, joints and tubes and 639 on the
seams of the floor's tiles are fitted together, 107 more are placed with the cameras held.

| how good | |
|---|---|
| the readings | corners and tubes 1.3 cm in the median, nine of ten within 3.3 cm |
| three frames that the fit never saw | foretold to 2.9, 2.4 and 1.4 cm (median); at worst 6 cm |
| whole boxes, each foretold from everything else in the picture | 1.9 cm in the median of 42 cases, at worst 4.9 cm. This test found what the one above cannot see, a box that stood 10 cm wrong as a whole |
| the scale | one length, a floor tile of 1.000 m; the tiles come out square to 0.5 %. The boxes' base plates and a panel then come out 1.21 and 1.22 m (4 ft: 1.219), the door 1.99 m (1.981). Good to 2 % |

**For a robot that only walks** every structure is something to go round, and the tubes and the rail close the ways between the boxes at 0.46 to 0.90 m. The floor is one piece of 68.0 m2,
but its east (28 m2, with the chaser's start) and its west (39 m2) meet only beside the six-sided box, in two gaps of 0.76 and 0.74 m, each good to 3 cm: a chase is about who
gets through them. The evader starts at one of eight places 4.5 to 11.3 m away on foot. Of the crossings tried (`data/*/meetup13/doors.json`) none is sure enough for a game, under any of the twelve cerebellums.

The bench beside the dark box, which makes one of the two gaps, stood there in all games of the video but one. The tyre is a ring of boxes whose hole is open. Seen from one place only, or estimated: the posts of the rig in the
north above 2 m, the depth of the desk in the north-east, the height of the wall. Where the floor ends in the west and north nothing marked: it is taken to end at the first of the gym's machines.

## The gym of Ultimate Tag at The Chainstore (2015)

`wct_2015.xml` is the same gym three months earlier, in December 2015, when World Chase Tag filmed Ultimate Tag there, an early form of its game that went through the whole hall:
20.8 x 11.9 m between its north wall and the wall under the gallery. In the west lies an open floor of black rubber with five vault boxes, bars between four of them, benches and steps; in the
middle stand two low six-sided posts, a trestle, a reception desk and a frame of rails; then light blocks, a cube, a platform 1.56 m high with a slab upright beside it, a bay of three slabs
and the stairs to the gallery; in the east decks, tables, mats, foam and frames of scaffold tube.

| file | contents |
|---|---|
| `wct_2015.xml` | the arena (`--arena wct2015`) |
| `wct_2015_walls.xml` | the same with four walls 2 m high, 1.0 m beyond where the floor is taken to end |
| `make_wct2015.py` | writes both files from the fit's numbers; standard library only |
| `measure/wct2015_readings.py`, `measure/wct2015_readings.fit.json` | the readings, and the fit: every number of the arena and of the cameras with its formal error |

The source is [Ultimate Tag at The Chainstore](https://www.youtube.com/watch?v=59zZFmS4Jgw) ([World Chase Tag, 2015](../docs/REFERENCES.md#wct2015)), 1920 x 1080: 687 readings in 12 frames from nine
camera places, four of them at a man's height on the floor, two on the gallery's stairs and three high ones of a camera on a player's head, fitted together with the lens; 11 more are placed with the cameras held.

| how good | |
|---|---|
| the readings | boards 1.7 cm in the median, nine of ten within 4.4 cm; tubes 0.5 cm, nine of ten within 1.5 cm |
| two frames that the fit never saw | foretold to 3.9 and 4.8 cm (median); at worst 20 cm, at a loose slab that was moved a little during the day |
| the scale | one length, the vault boxes of 1.22 m (4 ft); eight boards that should be as wide come out 1.20 to 1.28 m, a man on the cube 1.82 and 1.85 m tall. Good to 2 or 3 % |

**For a robot that only walks** the floor is one piece of 121.9 m2: the open hall in the west and, through a gap 0.9 m wide, a loop of 17.6 m round the cube, the long block and the platform.
No beam is high enough to walk under; bars, rails and decks between 0.35 and 1.33 m close the other ways. The evader starts at one of eight places 6 to 12 m away on foot. Of the crossings tried (`data/*/wct2015/doors.json`) one is sure enough for a game, one of six under `platforms-sprint`.

The hall went on for 5 m to the east, where no way on foot leads and many rails could not be read: that part is left out. Seen from one place only, or estimated: the wall under the gallery, the
stairs' slope and their single steps, the benches' height, the posts above 2 m, the closing board under the deck. The racks along the north wall and the space behind the desk are closed zones.
The things stand as they stood from 62 to 79 s of the video.

## The parkour park

`parkour_park.xml` is "Parkour S", an example area of the playground maker Lappset for its Cloxx parkour equipment: a
safety surface of 13 x 10 m with a climbing frame (Spider Cage S), a cube on its corner (Tic-Tac Cube M), monkey bars
on curved supports (Gibbonswing S), vault rails, three precision bars, three precision balls and an info sign: 243
solid parts (110 tubes of 60 mm, 74 balls, most of them the 200 mm balls at the tubes' joints, and 59 boxes). Robots do not climb any of it: they go round the
frames, between their posts and under the monkey bars at 1.73 m, and the chase is one of ways round things.

| file | contents |
|---|---|
| `parkour_park.xml` | the park |
| `parkour_park_walls.xml` | the same with four walls 2 m high, 1.0 m beyond its edges |
| `make_parkour_park.py` | writes both files from the products' sizes and the places read off the plan; standard library only |

The size of every product (length, width, height, the height of its platforms and rails) is from the maker's data
sheet of that product, which shows it from above and from the side in millimetres. Where each product stands and how
it is turned is read off the plan of the area in the maker's brochure, a small picture without measures: places are
good to about 0.3 m, turns to a few degrees. What neither shows (which sides of the cage carry bars, the cube's legs,
the place of the yellow ball) is our reading and is listed in the file's header, with the addresses of the sheets.
The sheets and the brochure belong to the maker and are not included.

```bash
python arena/make_parkour_park.py --check     # the two files are what the script writes
```

## The RoboMaster 2022 Battlefield

`rmua_2022.xml` models the field of the RoboMaster 2022 University AI Challenge in Shenzhen in June 2022.
The lines follow the inside of the 0.20 m high, 0.30 m thick wall around the 8.08 x 4.48 m field. The origin
is at the centre, x east along the long side, y north, z up.

| file | contents |
|---|---|
| `rmua_2022.xml` | the Battlefield with its wall, closed fence and four outposts |
| `rmua_2022_walls.xml` | the same with the benchmark's four walls 2 m high, 1 m beyond the lines (`--arena rmua2022`) |
| `make_rmua2022.py` | writes both files from the dimensions and readings below, standard library only |

The two sources belong to DJI / RoboMaster. Chapter 2 of the
[RoboMaster 2022 University AI Challenge Rules Manual V1.1](https://terra-1-g.djicdn.com/b2a076471c6c4b72b574a977334d3e05/RoboMaster%E8%B5%9B%E5%8A%A1%E8%B5%84%E6%96%99%E6%96%87%E4%BB%B6%E5%A4%B9/RoboMaster%202022%20University%20AI%20Challenge%20Rules%20Manual%20%20V1.1%20(20220111).pdf)
([RoboMaster Organizing Committee, 2022](../docs/REFERENCES.md#robomaster2022)) gives nominal dimensions with a tolerance of ±5%. Page 9 links the
[RMUA 2022 Battlefield 3D Model](https://terra-1-g.djicdn.com/b2a076471c6c4b72b574a977334d3e05/RoboMaster%E8%B5%9B%E5%8A%A1%E8%B5%84%E6%96%99%E6%96%87%E4%BB%B6%E5%A4%B9/RM2022/RMUA%202022%E5%9C%BA%E5%9C%B0%E4%B8%89%E7%BB%B4%E6%A8%A1%E5%9E%8B-0917.stp)
(STEP, `00-AI1702-ZONGZHUANG_ASM`, 17 September 2021).

All nine blocks in the model agree with the manual's dimensions to 1 mm. The model confirms the readings
of Figs. 2-2 and 2-3. B1 and B9 sit flush with their starting squares and the wall. B3 and B7 line up with
the ends of B2 and B8. B5 turns 45 degrees (250 × √2 = 353.6 mm across). The four starting squares sit
flush in the corners.

The model alone gives the fence and the individual outpost members. Each outpost has a post, two feet,
two braces, a mount and a plate. Each 30 mm square brace rises 570.5 mm over a run of 570.5 mm. At 45
degrees its length is 570.5 × √2 − 30 = 776.8 mm. The plate top is at 1768 mm in the model and in Figs. 2-9 and 2-6
(200 + 1568 mm). Section 2.4 gives 1786 mm for the mounted system.

We keep the four closed door leaves and omit the four open leaves and their frames. The 48 fence posts
start at the wall top (200 mm) to avoid embedding them in the wall. The 48 rails include eight door rails.
The model specifies 24 sheets 1 mm thick in the closed fence, with no material. We centre 10 mm solid
panels on those planes and give them zero alpha so film and depth rays pass through. Each member is one
box: the members of the fence and of an outpost overlap at their joints as in the model, and the panels
reach 4.5 mm into their frames. We choose the colours and chase starts and omit tags and logos. The
10 mm mat leaves the floor at z = 0. Markings and reflection patches are paint alone.

**For a robot that only walks** the floor is one piece of 20.55 m2 in both files, on the game's 0.10 m grid with
0.30 m clearance and no crossings. The chaser faces north in the south-west starting square C4. The eight evader
starts are 4.004 to 8.101 m away by shortest paths on that grid. Counting steps near obstacles at the higher
cost used by `ArenaMap.reach` gives 6.531 to 16.945. These are map calculations. In the games of the
fixed rules (`data/*/rmua2022/`) 54 and 62 of 64 chases end in a tag under the two trained cerebellums and a robot
falls in 5 and in none. The fence keeps the robots from the benchmark's walls, so the games with and without those
walls are the same. The blocks stand below a robot's knee: in each of the 5 falls it had touched one in its last
second.

```bash
python arena/make_rmua2022.py --check     # both files, lines, fence counts, containment, overlaps and start clearances
```
