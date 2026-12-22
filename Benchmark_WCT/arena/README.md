# arena: the arenas in MuJoCo

Every arena here is a place that exists, in its real measures, and each file says where its numbers come from.

| arena | files | what it is in the world |
|---|---|---|
| WCT Quad | `wct_quad.xml`, `wct_quad_walls.xml` | the competition arena of World Chase Tag, 12 x 12 m, full of structures |
| Kabaddi court | `kabaddi_court.xml`, `kabaddi_court_walls.xml` | the men's court of standard-style kabaddi, 13 x 10 m, open floor |
| Kho-kho field | `khokho_court.xml`, `khokho_court_walls.xml` | the playfield of the Kho Kho World Cup 2025, 22 x 16 m, two posts |

The two courts are played as this benchmark's chase, not by the rules of their sports. What a game needs of an arena
file, so that another can be added: the floor plane `floor`; the lines `line_north`, `line_south`, `line_east` and
`line_west` on the boundary of its competition area, from which the game reads the area's size; the site
`spawn_chaser`, where the chaser starts facing north, and sites `evader_start_0`, `_1` and so on, where an evader may
start; structures as boxes and capsules with the contact settings of `wct_quad.xml`; paint (lines, lanes, a mat's
colour) as boxes without collision in group 2; and beside it a `_walls` file that includes it and adds the body
`walls`, 1 m beyond the lines.

## The WCT Quad

`wct_quad.xml` is a metric model of the standard World Chase Tag arena, version 3: a 12 x 12 m competition area (the
official line at x, y = ±6.05 m), 18 structures of boards on 48 mm tubes, closed platforms and frames, all with real
collision, and the Starter Plate south of the line. Frame: the origin at the centre of the area, x east, y north, z up,
metres. Every element carries a comment with the source of its numbers.

| file | contents |
|---|---|
| `wct_quad.xml` | the arena |
| `wct_quad_walls.xml` | the same with four walls 2 m high, 1.0 m beyond the official line, that keep the robots in; touching them is no fault. Match 1 was played in it |
| `check_arena.py` | static check, standard library only: footprint, heights, board thickness, names, start sites |
| `verify_arena.py` | acceptance: the static check, loading in MuJoCo, probe drops, and pictures (needs matplotlib) |

The numbers come from the published specification (12 x 12 m area, 12.1 m equipment envelope, tallest obstacle
1.85 m, 18 mm boards), from a top-view drawing for the layout and scale, and from an oblique drawing through a pinhole
camera fitted to 107 corners and feet (median miss 1.4 px) for the heights. Heights are good to about 5 %, positions to
about 0.1 m; what no picture shows (the far sides of closed boxes, the spacing of posts) is estimated and marked so.
The drawings and the stills of broadcast matches it was checked against belong to others and are not included.

```bash
python arena/check_arena.py          # prints STATIC CHECK: PASS
```
