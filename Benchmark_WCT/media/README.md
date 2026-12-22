# media

All of game 34 of match 1, Sonnet 5.5 (red, chasing) against Opus 5.5 (blue), seed 5: a tag after 18.82 s.

| file | what |
|---|---|
| `benchmark_wct_g34.mp4` | the rendered replay: 1920 x 1080, 25 frames a second, real time, every frame one recorded state; the last frame is held 2.6 s with the result |
| `preview_g34.webp` | the same in real time at 12.5 frames a second, 880 pixels wide, for the front page |
| `still_g34_t09.48s.png` | 9.48 s, rendered at 3840 x 2160, with the broadcast graphics; `.jpg` is 1920 pixels wide |
| `tag_g34_t18.80s.png` | 18.80 s, the last recorded state before the tag, with a long lens; `.jpg` is 1920 pixels wide |
| `onboard_camera.png` | four pictures from the robots' own cameras, as a brain of the onboard RGB camera track gets them (`humanoid/camera.py`) |
| `plain_vs_rendered_t09.48s.jpg` | 9.48 s from the camera of the plain replay: MuJoCo's own ray casting (`benchmark/film.py`) and the rendered frame |

Made with [`../render`](../render) from [`../records/match1_wct_arena`](../records/match1_wct_arena). Every number on the
pictures (time, gap, speeds over the last 0.4 s, names, result) is read from the record. The hall and the materials are
invented; the robots, their poses, the arena and the timing are those of the simulation.
