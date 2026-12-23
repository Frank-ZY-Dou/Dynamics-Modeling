# media

The film and its pictures: game 34 of match 1, Sonnet 5.5 (red, chasing) against Opus 5.5 (blue), seed 5: a tag after
18.82 s, played in version 3 of the 12 m arena. They were rendered again on 2026-12-22, when the project had its name RobotWCT, which the boards and the
graphics now carry; the file names keep the folder's name.

| file | what |
|---|---|
| `benchmark_wct_g34.mp4` | the rendered replay: 1920 x 1080, 25 frames a second, real time, every frame one recorded state; the last frame is held 2.6 s with the result |
| `preview_g34.webp` | the same in real time at 12.5 frames a second, 880 pixels wide, for the front page |
| `still_g34_t09.48s.png` | 9.48 s, rendered at 3840 x 2160, with the broadcast graphics; `.jpg` is 1920 pixels wide |
| `tag_g34_t18.80s.png` | 18.80 s, the last recorded state before the tag, with a long lens; `.jpg` is 1920 pixels wide |
| `arena_quad.jpg` | version 3 of the WCT Quad from above a corner, the same game at 9.48 s; `_4k.jpg` is 3840 x 2160 |
| `arena_quad12.jpg`, `arena_quad12_close.jpg` | the WCT Quad, version 4: game 7 of [`../records/cerebellums_fixed_rules_quad12`](../records/cerebellums_fixed_rules_quad12) at 4.40 s, from above the south-west corner and from the ground at the west edge, the Sisters between the robots; `_4k.jpg` is 3840 x 2160 |
| `arena_quad8.jpg`, `arena_quad8_close.jpg` | the WCT 8 m Quad: game 31 of [`../records/cerebellums_fixed_rules_quad8`](../records/cerebellums_fixed_rules_quad8) at 9.00 s, from above the north-west corner and from the ground there; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2021.jpg`, `arena_wct2021_close.jpg` | the WCT garden arena of 2021: game 13 of [`../records/cerebellums_fixed_rules_wct2021`](../records/cerebellums_fixed_rules_wct2021) at 6.28 s, from above the south-west corner and from the place of the event's camera on its pole; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2017.jpg`, `arena_wct2017_close.jpg` | the WCT 2 arena of 2017: game 13 of [`../records/cerebellums_fixed_rules_wct2017`](../records/cerebellums_fixed_rules_wct2017) at 10.00 s, from above the south-west corner and from the place of the event's camera behind the Starter Plate; `_4k.jpg` is 3840 x 2160 |
| `arena_wct2016.jpg`, `arena_wct2016_close.jpg` | the WCT arena of 2016: game 19 of [`../records/cerebellums_fixed_rules_wct2016`](../records/cerebellums_fixed_rules_wct2016) at 10.20 s, from above the south-west corner and from the place of the event's camera high behind the start; `_4k.jpg` is 3840 x 2160 |
| `arena_kabaddi.jpg`, `arena_kabaddi_close.jpg` | the kabaddi court: game 13 of [`../records/cerebellums_fixed_rules_kabaddi`](../records/cerebellums_fixed_rules_kabaddi) at 22.68 s, from above a corner and from the court's edge; `_4k.jpg` is 3840 x 2160 |
| `arena_khokho.jpg`, `arena_khokho_close.jpg` | the kho-kho field: game 7 of [`../records/cerebellums_fixed_rules_khokho`](../records/cerebellums_fixed_rules_khokho) at 6.04 s; `_4k.jpg` is 3840 x 2160 |
| `arena_parkour.jpg`, `arena_parkour_close.jpg` | the parkour park: game 31 of [`../records/cerebellums_fixed_rules_parkour`](../records/cerebellums_fixed_rules_parkour) at 7.60 s, from above a corner and from the ground; `_4k.jpg` is 3840 x 2160 |
| `arena_rmua2022.jpg`, `arena_rmua2022_close.jpg` | the RoboMaster 2022 Battlefield: game 13 of [`../records/cerebellums_fixed_rules_rmua2022`](../records/cerebellums_fixed_rules_rmua2022) at 5.44 s, from above the south-west corner and from inside the field at its south side; the clear panels of its fence are not drawn; `_4k.jpg` is 3840 x 2160 |
| `match3_qwen_g09.mp4` | a second film, made the same way: game 9 of [`../records/match3_qwen_quad12`](../records/match3_qwen_quad12), Qwen3.8-27B (red, chasing) against Qwen4-35B-A3B (blue), seed 4, in version 4 of the 12 m arena: a tag after 18.46 s |
| `qwen4_vs_rules_g06.mp4` | game 6 of [`../records/qwen4_vs_rules`](../records/qwen4_vs_rules): Qwen4-35B-A3B chases the fixed rules, seed 3, in version 4 of the 12 m arena: a tag after 13.86 s |
| `qwen38_vs_rules_g00.mp4` | game 0 of [`../records/qwen38_vs_rules`](../records/qwen38_vs_rules): Qwen3.8-27B chases the fixed rules, seed 0, in version 4 of the 12 m arena: a tag after 13.22 s |
| `rmua2022_g13.mp4` | game 13 of [`../records/cerebellums_fixed_rules_rmua2022`](../records/cerebellums_fixed_rules_rmua2022), the game of `arena_rmua2022.jpg`: the cerebellum `walls-clean-s4` chases `moves-robust-s2` on the RoboMaster 2022 Battlefield, the fixed rules on both sides, seed 2: a tag after 7.98 s |
| `onboard_camera.png` | four pictures from the robots' own cameras, as a brain of the onboard RGB camera track gets them (`humanoid/camera.py`) |
| `plain_vs_rendered_t09.48s.jpg` | 9.48 s from the camera of the plain replay: MuJoCo's own ray casting (`benchmark/film.py`) and the rendered frame |

Made with [`../render`](../render) from [`../records/match1_wct_arena`](../records/match1_wct_arena) and, the four
films below the first, from the records their rows name. Every number on the
pictures (time, gap, speeds over the last 0.4 s, names, result) is read from the record. The hall and the materials are
invented; the robots, their poses, the arena and the timing are those of the simulation.

The four later films are 1920 x 1080 at 25 frames a second in real time like the first, every frame one recorded state
and the last held 2.6 s with the result. They are lighter: rendered on 2026-12-23 with `venue.py --samples 128` (the
first with 256) and written with `overlay.py --quality 20` (the first with 16), 29 MB together. Their second lines
are set with `--subtitle`: "A language model steers the chaser, the fixed rules the evader" in the two games against
the fixed rules, "The fixed rules on both sides, each robot under its own cerebellum" on the Battlefield, where the
name over a robot is its cerebellum's.
