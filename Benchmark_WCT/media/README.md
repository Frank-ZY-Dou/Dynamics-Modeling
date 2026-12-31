# media

The film of the front page is a chase on the arena `levels` (the first two rows). Before it, it was game 23 of the exam of Qwen3.8-27B in version 2 of the game, and in version 1 game 7 of match 3. The first film
and its pictures: game 34 of match 1, Sonnet 5.5 (red, chasing) against Opus 5.5 (blue), seed 5: a tag after
18.82 s, played in version 3 of the 12 m arena. They were rendered again on 2026-12-22, when the project had its name RobotWCT, which the boards and the
graphics now carry; the file names keep the folder's name.

| file | what |
|---|---|
| `robotwct_levels.mp4` | the film of the front page: the Planner (blue) runs from the fixed rules (red) up a stair, over a tower of 1.2 m and down the stair on the other side, both robots on `wct_platforms`; 3.6 to 13.1 s of a chase of 26.2 s, in a white studio, 1920 x 1080, 25 frames a second, real time, every frame one recorded state, with paler copies of each robot as it was 0.35 and 0.7 s before |
| `preview_levels.webp` | the same at 12.5 frames a second, 880 pixels wide, for the front page |
| `levels_stairs.jpg`, `levels_drop.jpg`, `levels_climb.jpg`, `levels_gate.jpg`, `levels_gates.jpg`, `levels_down.jpg` | moments of recorded chases on generated arenas (`map_123`, `map_120`, `map_004`, `map_117`, `map_116`, `map_115`), with paler copies of both robots as they were 0.35, 0.7 and 1.05 s before |
| `robotwct_v2_qwen38.mp4` | game 23 of the exam of Qwen3.8-27B ([`../records/exam/qwen38`](../records/exam/qwen38)), who runs (blue) from the fixed rules (red) and is tagged after 22.88 s, in version 2 of the game; cut from four cameras that [`../render/director.py`](../render/director.py) placed; 1920 x 1080, 25 frames a second, real time, every frame one recorded state; the last frame is held 2.6 s with the result |
| `preview_v2_qwen38.webp` | the same from 10.5 s on, in real time at 12.5 frames a second, 880 pixels wide |
| `benchmark_wct_qwen_g07.mp4` | the film of version 1: game 7 of match 3, Qwen3.8-27B (red, chasing) against Qwen4-35B-A3B (blue), a tag after 25.98 s in version 4 of the 12 m arena; cut from six cameras that [`../render/director.py`](../render/director.py) placed close to the robots; 1920 x 1080, 25 frames a second, real time, every frame one recorded state; the last frame is held 2.6 s with the result |
| `preview_qwen_g07.webp` | the same from 11 s on, in real time at 12.5 frames a second, 880 pixels wide, for the front page |
| `dodge.webp` | the picture of [the first finding](../docs/RESULTS.md#controllers-hold-back-from-the-robot-that-they-chase) of version 2: a chase of the fixed rules in the 12 m arena, seed 2142, played on twice from the state at 4.08 s and drawn at 5.44 s, and two experiments in nine arenas |
| `where.webp` | [where a better brain pays](../docs/RESULTS.md#where-a-better-brain-pays): the nine arenas from above, their floors coloured by how long an ideal evader lasts from there, and what the better of the planner and the map-based MPC brain gains in each |
| `cards.webp` | the brains' cards: the scores of the reference match (`../benchmark/leaderboard.py --cards`) drawn by [`../render/cards.py`](../render/cards.py); every robot in its brain's colour, in a stride of one of its own recorded games |
| `cards_cerebellums.webp` | the same for the cerebellums (`--layer cerebellums`) |
| `benchmark_wct_g34.mp4` | the rendered replay: 1920 x 1080, 25 frames a second, real time, every frame one recorded state; the last frame is held 2.6 s with the result |
| `preview_g34.webp` | the same in real time at 12.5 frames a second, 880 pixels wide, for the front page |
| `still_g34_t09.48s.png` | 9.48 s, rendered at 3840 x 2160, with the broadcast graphics; `.jpg` is 1920 pixels wide |
| `tag_g34_t18.80s.png` | 18.80 s, the last recorded state before the tag, with a long lens; `.jpg` is 1920 pixels wide |
| `arena_quad.jpg` | version 3 of the WCT Quad from above a corner, the same game at 9.48 s; `_4k.jpg` is 3840 x 2160 |
| `arena_quad12.jpg`, `arena_quad12_close.jpg` | the WCT Quad, version 4: game 7 of [`../records/cerebellums_fixed_rules_quad12`](../version1/records/cerebellums_fixed_rules_quad12) at 4.40 s, from above the south-west corner and from the ground at the west edge, the Sisters between the robots; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2026.jpg`, `arena_wct2026_close.jpg` | the 12 m Quad of WCT 7 of 2026: game 25 of [`../records/cerebellums_fixed_rules_wct2026`](../version1/records/cerebellums_fixed_rules_wct2026) at 17.16 s from above the north-west corner, and at 29.40 s from the place of the event's camera there; `_4k.jpg` is 3840 x 2160 |
| `arena_quad8.jpg`, `arena_quad8_close.jpg` | the WCT 8 m Quad: game 31 of [`../records/cerebellums_fixed_rules_quad8`](../version1/records/cerebellums_fixed_rules_quad8) at 9.00 s, from above the north-west corner and from the ground there; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2021.jpg`, `arena_wct2021_close.jpg` | the WCT garden arena of 2021: game 13 of [`../records/cerebellums_fixed_rules_wct2021`](../version1/records/cerebellums_fixed_rules_wct2021) at 6.28 s, from above the south-west corner and from the place of the event's camera on its pole; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2017.jpg`, `arena_wct2017_close.jpg` | the WCT 2 arena of 2017: game 13 of [`../records/cerebellums_fixed_rules_wct2017`](../version1/records/cerebellums_fixed_rules_wct2017) at 10.00 s, from above the south-west corner and from the place of the event's camera behind the Starter Plate; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2016.jpg`, `arena_wct2016_close.jpg` | the WCT arena of 2016: game 19 of [`../records/cerebellums_fixed_rules_wct2016`](../version1/records/cerebellums_fixed_rules_wct2016) at 10.20 s, from above the south-west corner and from the place of the event's camera high behind the start; `_4k.jpg` is 3840 x 2160 |
| `arena_meetup13.jpg`, `arena_meetup13_close.jpg` | the arena of WCT's Meetup 13 of 2016: games 31 of [`../records/cerebellums_fixed_rules_meetup13`](../version1/records/cerebellums_fixed_rules_meetup13) at 29.56 s from above the north side, and 43 at 11.72 s from the place of the event's camera; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2015.jpg`, `arena_wct2015_close.jpg` | the gym of 2015: game 19 of [`../records/cerebellums_fixed_rules_wct2015`](../version1/records/cerebellums_fixed_rules_wct2015) at 22.12 s from above the south side, and at 24.16 s from lower down; `_4k.jpg` is 3840 x 2160 |
| `arena_kabaddi.jpg`, `arena_kabaddi_close.jpg` | the kabaddi court: game 13 of [`../records/cerebellums_fixed_rules_kabaddi`](../version1/records/cerebellums_fixed_rules_kabaddi) at 22.68 s, from above a corner and from the court's edge; `_4k.jpg` is 3840 x 2160 |
| `arena_khokho.jpg`, `arena_khokho_close.jpg` | the kho-kho field: game 7 of [`../records/cerebellums_fixed_rules_khokho`](../version1/records/cerebellums_fixed_rules_khokho) at 6.04 s; `_4k.jpg` is 3840 x 2160 |
| `arena_parkour.jpg`, `arena_parkour_close.jpg` | the parkour park: game 31 of [`../records/cerebellums_fixed_rules_parkour`](../version1/records/cerebellums_fixed_rules_parkour) at 7.60 s, from above a corner and from the ground; `_4k.jpg` is 3840 x 2160 |
| `arena_rmua2022.jpg`, `arena_rmua2022_close.jpg` | the RoboMaster 2022 Battlefield: game 13 of [`../records/cerebellums_fixed_rules_rmua2022`](../version1/records/cerebellums_fixed_rules_rmua2022) at 5.44 s, from above the south-west corner and from inside the field at its south side; the clear panels of its fence are not drawn; `_4k.jpg` is 3840 x 2160 |
| `onboard_camera.png` | four pictures from the robots' own cameras, as a brain of the onboard RGB camera track gets them (`humanoid/camera.py`) |
| `plain_vs_rendered_t09.48s.jpg` | 9.48 s from the camera of the plain replay: MuJoCo's own ray casting (`benchmark/film.py`) and the rendered frame |

Made with [`../render`](../render) from [`../records/match1_wct_arena`](../version1/records/match1_wct_arena). Every number on the
pictures (time, gap, speeds over the last 0.4 s, names, result) is read from the record. The hall and the materials are
invented; the robots, their poses, the arena and the timing are those of the simulation.
