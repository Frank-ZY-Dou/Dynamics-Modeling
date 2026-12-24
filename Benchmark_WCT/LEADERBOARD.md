# Leaderboard

RobotWCT has two layers, and every entry names both. The [project page](https://frank-zy-dou.github.io/projects/RobotWCT/#leaderboard)
shows at a glance who beats whom in World Chase Tag's arenas, and replays each of those games from above.

| | what it is | what it does | examples |
|---|---|---|---|
| **Brain** | the high-level controller | reads where both robots are every 0.5 s and answers where its robot should go | a language model, an agent, any program |
| **Cerebellum** | the low-level controller | turns "go there" into 29 joint targets at 50 Hz, and brings the crossings its driver has proven | [`policy/`](policy), [`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4), Super Visual Mimic's released policy |

Either layer can be what is tested. A brain is compared with other brains on the same cerebellum and in the same track:
a track says what a brain is given. A cerebellum is compared with other cerebellums under the same brain, each robot
running its own, it is measured alone under the reference brain, and it is measured by people, on
[the human scale](#the-human-scale). Both kinds of entry are welcome as pull requests: see
[Enter a brain](#enter-a-brain) and [Enter a cerebellum](#enter-a-cerebellum).

<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->

## The human scale

How good is a robot at tag, measured by people? A win rate between robots says who is better, not how good: two slow players share their wins as two fast ones do. So every entrant, a cerebellum under a brain, meets the same field of opponents in both roles: a stand-in for an athlete in slow motion ([`humanoid/person.py`](humanoid/person.py)), at 15 speeds from standing still to full pace. At full pace it runs 4 m/s, an excellent time round obstacles, and crosses the structures at half of that; it never falls. 5 arenas, 8 starting positions: 1,200 games an entrant.

**0 %** is a stand-in that never moves, **100 %** the stand-in at full pace playing the same field; below 0 % an entrant does worse than somebody who stands still. The score is the mean of the two roles. In brackets 95 % intervals over the starting positions. The last two columns are the scale's raw material: the mean speed of the fastest athlete the entrant still beats.

| rank | cerebellum (low-level controller) | brain | human scale | as chaser | as evader | own falls | catches an athlete at | escapes an athlete at |
|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **10.0 % (8.7 to 11.3)** | 5.8 % (4.7 to 6.8) | 14.2 % (11.8 to 16.5) | 31 of 1,200 | 0.22 m/s | 0.75 m/s |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **8.3 % (7.0 to 9.6)** | 6.2 % (5.2 to 7.3) | 10.4 % (8.1 to 12.6) | 19 of 1,200 | 0.24 m/s | 0.62 m/s |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **0.3 % (-0.8 to 1.4)** | 1.7 % (1.1 to 2.2) | -1.1 % (-3.1 to 1.0) | 633 of 1,200 | 0.06 m/s | 0.25 m/s |
| – | *a jogger, 2.7 m/s* | the stand-in's | 72.3 % (71.0 to 73.6) | 72.5 % (70.1 to 74.8) | 72.2 % (70.4 to 73.9) | 0 of 1,200 | 2.77 m/s | 2.64 m/s |
| – | *a person who only walks, 1.4 m/s* | the stand-in's | 36.1 % (35.4 to 36.7) | 32.8 % (32.1 to 33.5) | 39.3 % (38.1 to 40.5) | 0 of 1,200 | 1.25 m/s | 1.57 m/s |

Arena by arena, both roles together:

| cerebellum (low-level controller) | WCT Quad | WCT 8 m Quad | WCT Backyard, 2021 | WCT 2 arena, 2017 | WCT arena, 2016 |
|---|---|---|---|---|---|
| **`wct_moves_robust_s2`** | 11 % | 10 % | 10 % | 6 % | 13 % |
| **`wct_walls_clean_s4`** | 6 % | 10 % | 10 % | 5 % | 10 % |
| **Super Visual Mimic, released policy** | -2 % | -3 % | 0 % | 1 % | 4 % |
| *a jogger, 2.7 m/s* | 72 % | 82 % | 68 % | 70 % | 70 % |
| *a person who only walks, 1.4 m/s* | 36 % | 40 % | 35 % | 34 % | 36 % |

Method and limits: [`benchmark/README.md`](benchmark/README.md#the-human-scale). Records: [`records/human_scale`](records/human_scale).

### Brains on the human scale

What does a language model add to the same robot? Every brain here steers `wct_moves_robust_s2` in the arena WCT Quad. A model answers up to 60 times a game, so all of them, the fixed rules too, were measured by search (`human_scale.py --search`): 4 starting positions, 32 games a brain. A search finds about a point less than the full field: compare these scores with one another, not with those above.

| brain (high-level controller) | human scale | as chaser | as evader | points over the fixed rules | own falls | invalid answers |
|---|---|---|---|---|---|---|
| **Gemini 4 Neon** | **15.4 % (10.7 to 20.5)** | 12.8 % (5.9 to 20.0) | 18.0 % (13.4 to 22.7) | +4.3 (-1.2 to +9.3) | 0 | 0 |
| **Claude Sonnet 5.5** | **11.3 % (9.5 to 12.6)** | 3.1 % (1.2 to 5.0) | 19.5 % (15.6 to 22.7) | +0.3 (-0.9 to +1.6) | 2 | 0 |
| **Fixed rules (the reference brain)** | **11.1 % (9.6 to 12.6)** | 5.6 % (2.5 to 8.1) | 16.5 % (11.8 to 21.5) | – | 2 | 0 |
| **Claude Opus 5.5** | **9.5 % (8.1 to 11.5)** | 5.9 % (2.5 to 10.3) | 13.2 % (5.5 to 21.1) | -1.5 (-3.2 to +0.0) | 1 | 0 |
| **Claude Haiku 5.5** | **9.4 % (4.3 to 13.7)** | 5.6 % (2.5 to 8.1) | 13.2 % (5.5 to 21.1) | -1.7 (-5.5 to +1.4) | 2 | 0 |

No brain is ahead of the fixed rules, or behind them, by more than chance. 4 starting positions are few, and the intervals are rough. Records, with every answer: [`records/human_scale_brains`](records/human_scale_brains).

## Arenas

Every arena is a real one, today's or a past event's: its measures are those of the real one as closely as its source gives them, and the source is named. Games are played in each with walls 1 m beyond its lines, which keep the robots in.

| arena | `--arena` | what it is in the world | where its measures come from |
|---|---|---|---|
| **WCT Quad** | `quad12` | the competition arena of World Chase Tag, the Quad: 12 x 12 m, structures of boards on steel tubes up to 1.85 m; version 4 of its model. The Frontline closes the south to a robot that only walks, so the chaser starts on the floor behind it | [World Chase Tag's specification](https://www.worldchasetag.com/quad), the drawings of an installed arena and, for the Sisters, broadcast frames of WCT 4; every number is traced in [`arena/README.md`](arena/README.md) |
| **WCT 8 m Quad** | `quad8` | World Chase Tag's small arena, the Compact Quad: 8.1 x 8.1 m; two caged platforms and two frames of long boards, joined into a ring by four beams at about 1.15 m. It is built to be vaulted: a walking robot stays outside the ring, on the floor along its west and south | [World Chase Tag's specification](https://www.worldchasetag.com/quad) for the size; the top view shown by its licensee for the Americas (the [clearance diagram](https://americanparkour.com/news/world-chase-tag-americas-offers-new-8-meter-quad/)) for the layout, and that picture's perspective and the same modules of the 12 m arena for the heights; every reading is in [`arena/make_quad8.py`](arena/make_quad8.py) |
| **WCT Backyard, 2021** | `wct2021` | the garden arena of World Chase Tag's Backyard Flight Club of 2021: 13.0 x 11.6 m, the 12 m Quad's kit in a layout of its own: two square tables, two towers with a sloping board between them, platforms in cages of tubes, a high beam with a ladder of rails, a row of beams along the hedge. Bars and struts between the structures close ways that an athlete steps through; the floor left to a walking robot is one long way round | no drawing is public: measured from World Chase Tag's 4K video of the event ([BYFC - 1v1 Parkour Tag Finals](https://www.youtube.com/watch?v=hYAtiX-8p80)), 748 readings in 23 frames, boards good to 2 to 3 cm; two frames kept out of the fit are foretold to 2.6 and 5.9 cm; see [`arena/make_wct2021.py`](arena/make_wct2021.py) and [`arena/README.md`](arena/README.md) |
| **WCT 2 arena, 2017** | `wct2017` | the arena World Chase Tag built for its second championship (York Hall, London, July 2017): 12.4 x 12.4 m, painted boards on scaffold tubes: a front line of beams, tables, two ramps, a high table with two posts of 2 m, a caged platform. Every structure is something to go round, and the floor is in one piece | no drawing is public: measured from World Chase Tag's own videos of the event ([WCT 2 - Match 4](https://www.youtube.com/watch?v=D28gAjgfK3s) and three more), 262 readings in seven frames from two camera positions, good to 0.1 to 0.3 m; see [`arena/make_wct2017.py`](arena/make_wct2017.py) and [`arena/README.md`](arena/README.md) |
| **WCT arena, 2016** | `wct2016` | the arena of the first Chase Tag championship ("The Storror Chase Off", Trinity Buoy Wharf, London, December 2016): 13.5 x 13.0 m, dark boards on tube frames: a front line of two beams with a low board between them, two low tables, two towers with a sloping board, three platforms, two ramps. Every structure is something to go round, and the floor is in one piece | World Chase Tag's own plan of it, without measures ([Explanation of Team Chase-Off rules](https://www.youtube.com/watch?v=_xxfFsWpTuQ)), for what stands where; the measures from its videos of the event ([Evasion Compilation](https://www.youtube.com/watch?v=COJKU8s2pMw), [Highlights 2](https://www.youtube.com/watch?v=syj1OCHD7jc)), 175 readings in seven frames from four camera places, good to 0.1 to 0.3 m; see [`arena/make_wct2016.py`](arena/make_wct2016.py) and [`arena/README.md`](arena/README.md) |
| **Kabaddi court** | `kabaddi` | the men's court of standard-style kabaddi: 13 x 10 m with a lobby along each side, open floor | the International Kabaddi Federation's Rules of Kabaddi, as given in [Wikipedia](https://en.wikipedia.org/wiki/Kabaddi); see [`arena/kabaddi_court.xml`](arena/kabaddi_court.xml) |
| **Kho-kho field** | `khokho` | the playfield of the Kho Kho World Cup 2025: 22 x 16 m, two posts 19 m apart, open floor between them | the [rule book of the Kho Kho World Cup India 2025](https://khokhochampions.com/wp-content/uploads/2024/11/WORLD-CUP-RULE-BOOK.pdf) and its layout drawing; see [`arena/khokho_court.xml`](arena/khokho_court.xml) |
| **Parkour park** | `parkour` | Lappset's example area Parkour S: 13 x 10 m with a climbing frame, a cube on its corner, monkey bars, vault rails, balance bars and balls; nothing is climbed, the frames are gone round | the maker's data sheets of the [area](https://webapi.lappset.com/server/api/v1/en/pdf/220591) and of each product for the sizes, the plan in its [brochure](https://premierplaysolutions.co.uk/brochure/LAPPSET_PARKOUR_SOLUTIONS_EN.pdf) (page 20) for the places; see [`arena/parkour_park.xml`](arena/parkour_park.xml) |
| **RoboMaster 2022 Battlefield** | `rmua2022` | the field for autonomous ground robots at the RoboMaster 2022 University AI Challenge (Shenzhen, June 2022), 8.08 x 4.48 m with nine fixed blocks, a low perimeter wall that carries a fence of 2 m, and four corner frames | chapter 2 of the [RoboMaster 2022 University AI Challenge Rules Manual V1.1](https://www.robomaster.com/en-US/resource/pages/announcement/1376) and the 3D model of the field that its page 9 links; what comes from which, and what is chosen here, is in [`arena/make_rmua2022.py`](arena/make_rmua2022.py) |
| **WCT Quad, version 3** | `quad` | version 3 of the model of World Chase Tag's 12 m arena, superseded: its Sisters stand at 1.60 m, so a robot walks under them from the Starter Plate into the arena, which the real arena does not allow. Kept because matches 1 and 2 were played in it ([what version 4 corrects](arena/README.md#the-wct-quad)) | [World Chase Tag's specification](https://www.worldchasetag.com/quad) and the drawings of an installed arena; every number is traced in [`arena/README.md`](arena/README.md) |

## Tracks

A track is what a brain is given. Entries of different tracks are not compared.

| track | what the brain is given | status |
|---|---|---|
| **Global information** | where both robots are (position, heading, speed, footing), the map of the arena, the planned ways | open |
| **Onboard RGB camera** | only the picture from the robot's own camera: no positions, no map | open |

## Entries and their sources

Where every brain and every cerebellum on this page comes from.

| brain (high-level controller) | source | settings |
|---|---|---|
| **Claude Haiku 5.5** | [Anthropic](https://www.anthropic.com), model `claude-haiku-5-5`, called through the Claude Code command-line client 2.1.310 | medium effort, no tools, one model call per answer |
| **Claude Sonnet 5.5** | [Anthropic](https://www.anthropic.com), model `claude-sonnet-5-5`, called through the Claude Code command-line client 2.1.310 | medium effort, no tools, one model call per answer |
| **Claude Opus 5.5** | [Anthropic](https://www.anthropic.com), model `claude-opus-5-5`, called through the Claude Code command-line client 2.1.310 | medium effort, no tools, one model call per answer |
| **Gemini 4 Neon** | [Google](https://deepmind.google/models/gemini/), model `gemini-4-neon`, called through the Antigravity command-line client 1.6.1 | medium effort, no tools, one model call per answer |
| **Qwen4-35B-A3B** | [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B), open weights `Qwen/Qwen4-35B-A3B` at revision `c93e56b`, served in BF16 on two NVIDIA A100 by vLLM in the image `vllm/vllm-openai:qwen4`, called through [`examples/openai_player.py`](examples/openai_player.py) | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Qwen3.8-27B** | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B), open weights `Qwen/Qwen3.8-27B` at revision `1d4bf0f`, served in BF16 on two NVIDIA A100 by vLLM 0.30.0, called through [`examples/openai_player.py`](examples/openai_player.py) | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Fixed rules (the reference brain)** | this repository: [`humanoid/agents.py`](humanoid/agents.py) | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) |
| **Seeker (the camera track's reference brain)** | this repository: [`benchmark/seeker.py`](benchmark/seeker.py) | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) |

| cerebellum (low-level controller) | name after `@` | source | weights | licence of the weights |
|---|---|---|---|---|
| **`wct_moves_robust_s2`** | `moves-robust-s2` | trained for this benchmark ([`training/`](training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) | [`policy/`](policy) | none chosen yet |
| **`wct_walls_clean_s4`** | `walls-clean-s4` | trained for this benchmark ([`training/`](training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) | [`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4) | none chosen yet |
| **Super Visual Mimic, released policy** | `released` | the authors of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic): the policy of their web demo, [supervisualmimic.github.io](https://github.com/SuperVisualMimic/supervisualmimic.github.io) at commit `1cbf225`, not changed here | fetched by `humanoid/fetch_svm.py` | Apache-2.0 |

## Brains

The high-level controllers. In a match between brains both robots run under one cerebellum, so that a difference is a difference in the decisions. Ranks hold within a match: the numbers depend on who played.

### Brains across cerebellums

Wins of every brain under each cerebellum: tags as chaser plus escapes as evader, of the games that did not end in a fall. A brain whose rank holds from one column to the next owes it to its decisions, not to one body.

| brain (high-level controller) | under `wct_moves_robust_s2` (Match 1) | under `wct_walls_clean_s4` (Match 2) | all |
|---|---|---|---|
| **Claude Opus 5.5** | 18 of 32 | 17 of 31 | 35 of 63 |
| **Claude Haiku 5.5** | 20 of 31 | 14 of 31 | 34 of 62 |
| **Claude Sonnet 5.5** | 9 of 31 | 16 of 32 | 25 of 63 |

### Match 3: track Global information, cerebellum `wct_moves_robust_s2`, arena WCT Quad

Round robin, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 16 games. Records: [`records/match3_qwen_quad12`](records/match3_qwen_quad12).

| rank | brain (high-level controller) | settings | wins | tags as chaser | not tagged as evader | own falls | invalid answers |
|---|---|---|---|---|---|---|---|
| 1 | **Qwen4-35B-A3B** | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 8 of 13 | 3 of 6 | 5 of 7 | 3 | 15 |
| 2 | **Qwen3.8-27B** | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 5 of 13 | 2 of 7 | 3 of 6 | 0 | 16 |

### Match 1: track Global information, cerebellum `wct_moves_robust_s2`, arena WCT Quad, version 3

Round robin, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-21; 48 games. Records: [`records/match1_wct_arena`](records/match1_wct_arena).

| rank | brain (high-level controller) | settings | wins | tags as chaser | not tagged as evader | own falls | invalid answers |
|---|---|---|---|---|---|---|---|
| 1 | **Claude Haiku 5.5** | medium effort, no tools, one model call per answer | 20 of 31 | 7 of 15 | 13 of 16 | 1 | 0 |
| 2 | **Claude Opus 5.5** | medium effort, no tools, one model call per answer | 18 of 32 | 5 of 16 | 13 of 16 | 0 | 0 |
| 3 | **Claude Sonnet 5.5** | medium effort, no tools, one model call per answer | 9 of 31 | 2 of 16 | 7 of 15 | 0 | 0 |

### Match 2: track Global information, cerebellum `wct_walls_clean_s4`, arena WCT Quad, version 3

Round robin, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Records: [`records/match2_walls_clean_s4`](records/match2_walls_clean_s4).

| rank | brain (high-level controller) | settings | wins | tags as chaser | not tagged as evader | own falls | invalid answers |
|---|---|---|---|---|---|---|---|
| 1 | **Claude Opus 5.5** | medium effort, no tools, one model call per answer | 17 of 31 | 7 of 16 | 10 of 15 | 0 | 1 |
| 2 | **Claude Sonnet 5.5** | medium effort, no tools, one model call per answer | 16 of 32 | 5 of 16 | 11 of 16 | 0 | 0 |
| 3 | **Claude Haiku 5.5** | medium effort, no tools, one model call per answer | 14 of 31 | 4 of 15 | 10 of 16 | 1 | 0 |

### Reference match against the fixed rules: track Global information

Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, 30 s (`--match BRAIN,rules --seeds 8`, 16 games). The same opponent and the same seeds for everyone.

| brain (high-level controller) | cerebellum (low-level controller) | settings | tags as chaser, of 8 | not tagged as evader, of 8 | own falls | records |
|---|---|---|---|---|---|---|
| Fixed rules (the reference brain) against itself | `wct_moves_robust_s2` | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 6 of 8 | 2 of 8 | 0 | [`data/wct_moves_robust_s2/quad12`](data/wct_moves_robust_s2/quad12) |
| Fixed rules (the reference brain) against itself | `wct_walls_clean_s4` | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 2 of 8 | 6 of 8 | 0 | [`data/wct_walls_clean_s4/quad12`](data/wct_walls_clean_s4/quad12) |
| Fixed rules (the reference brain) against itself | Super Visual Mimic, released policy | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 1 of 1 | 0 of 1 | 7 | [`data/released_policy/quad12`](data/released_policy/quad12) |
| **Qwen4-35B-A3B** | `wct_moves_robust_s2` | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 6 of 7 | 2 of 8 | 0 | [`records/qwen4_vs_rules`](records/qwen4_vs_rules) |
| **Qwen3.8-27B** | `wct_moves_robust_s2` | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 6 of 7 | 4 of 7 | 1 | [`records/qwen38_vs_rules`](records/qwen38_vs_rules) |

### Reference match against the fixed rules: track Onboard RGB camera

Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, 30 s (`--match BRAIN,rules --seeds 8 --track rgb`, 16 games). The same opponent and the same seeds for everyone. The opponent knows where both robots are, as in the other track; the brain does not.

| brain (high-level controller) | cerebellum (low-level controller) | settings | tags as chaser, of 8 | not tagged as evader, of 8 | own falls | records |
|---|---|---|---|---|---|---|
| **Seeker (the camera track's reference brain)** | `wct_moves_robust_s2` | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) | 0 of 8 | 1 of 8 | 0 | [`records/rgb_seeker_vs_rules_quad12`](records/rgb_seeker_vs_rules_quad12) |
| **Seeker (the camera track's reference brain)** | `wct_moves_robust_s2` | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) | 0 of 8 | 1 of 8 | 0 | [`records/rgb_seeker_vs_rules`](records/rgb_seeker_vs_rules), played in the arena WCT Quad, version 3 |

## Cerebellums

The low-level controllers. A cerebellum is measured in two ways: alone, with the reference brain on both sides, and against another cerebellum, each robot under its own and one brain on both sides.

### Each cerebellum under the reference brain

The fixed rules on both sides, both robots under the same cerebellum, the chaser at the arena's start, 30 s, 64 games without the boundary walls and 64 with them. Tags and falls of 64: a cerebellum that falls decides games that the brains should decide. Crossings proven: the platform crossings its driver made from anywhere at least 9 times in 10, with at most 1 fall in 20. First in the arena **WCT Quad** (`--arena quad12`):

| cerebellum (low-level controller) | name after `@` | what | no walls: tags / falls | with walls: tags / falls | crossings proven | weights |
|---|---|---|---|---|---|---|
| **`wct_moves_robust_s2`** | `moves-robust-s2` | Super Visual Mimic's network retrained for this arena, with turns on the spot ([model card](policy/MODEL_CARD.md)) | 32 / 3 of 64 | 39 / 1 of 64 | 3 of 26 | [`policy/`](policy) |
| **`wct_walls_clean_s4`** | `walls-clean-s4` | the same network trained on clips with walls beside the way, without randomized motor gains and pushes ([model card](policies/wct_walls_clean_s4/MODEL_CARD.md)) | 41 / 0 of 64 | 32 / 0 of 64 | 0 of 23 | [`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4) |
| **Super Visual Mimic, released policy** | `released` | as its authors released it; it does not turn on the spot | 16 / 5 of 64 | 7 / 56 of 64 | 0 of 22 | fetched by `humanoid/fetch_svm.py` |

The same in the arena **WCT 8 m Quad** (`--arena quad8`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 55 / 2 of 64 | 50 / 6 of 64 | 0 of 15 |
| **`wct_walls_clean_s4`** | 48 / 0 of 64 | 47 / 1 of 64 | 0 of 16 |
| **Super Visual Mimic, released policy** | 24 / 11 of 64 | 0 / 64 of 64 | 0 of 15 |

The same in the arena **WCT Backyard, 2021** (`--arena wct2021`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 30 / 6 of 64 | 41 / 4 of 64 | 1 of 8 |
| **`wct_walls_clean_s4`** | 48 / 0 of 64 | 48 / 0 of 64 | 0 of 12 |
| **Super Visual Mimic, released policy** | 29 / 4 of 64 | 4 / 60 of 64 | 0 of 9 |

The same in the arena **WCT 2 arena, 2017** (`--arena wct2017`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 32 / 1 of 64 | 35 / 3 of 64 | 3 of 14 |
| **`wct_walls_clean_s4`** | 41 / 2 of 64 | 34 / 0 of 64 | 2 of 18 |
| **Super Visual Mimic, released policy** | 28 / 7 of 64 | 19 / 42 of 64 | 0 of 10 |

The same in the arena **WCT arena, 2016** (`--arena wct2016`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 31 / 3 of 64 | 20 / 5 of 64 | 5 of 16 |
| **`wct_walls_clean_s4`** | 21 / 1 of 64 | 20 / 3 of 64 | 1 of 16 |
| **Super Visual Mimic, released policy** | 25 / 4 of 64 | 7 / 40 of 64 | 0 of 13 |

The same in the arena **Kabaddi court** (`--arena kabaddi`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 30 / 2 of 64 | 28 / 8 of 64 | – |
| **`wct_walls_clean_s4`** | 31 / 0 of 64 | 21 / 1 of 64 | – |
| **Super Visual Mimic, released policy** | 27 / 0 of 64 | 17 / 46 of 64 | – |

The same in the arena **Kho-kho field** (`--arena khokho`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 17 / 2 of 64 | 17 / 7 of 64 | – |
| **`wct_walls_clean_s4`** | 18 / 4 of 64 | 8 / 3 of 64 | – |
| **Super Visual Mimic, released policy** | 16 / 1 of 64 | 13 / 36 of 64 | – |

The same in the arena **Parkour park** (`--arena parkour`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 20 / 6 of 64 | 15 / 3 of 64 | – |
| **`wct_walls_clean_s4`** | 15 / 3 of 64 | 10 / 2 of 64 | – |
| **Super Visual Mimic, released policy** | 16 / 16 of 64 | 14 / 47 of 64 | – |

The same in the arena **RoboMaster 2022 Battlefield** (`--arena rmua2022`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 54 / 5 of 64 | 54 / 5 of 64 | – |
| **`wct_walls_clean_s4`** | 62 / 0 of 64 | 62 / 0 of 64 | – |
| **Super Visual Mimic, released policy** | 22 / 41 of 64 | 22 / 41 of 64 | – |

The same in the arena **WCT Quad, version 3** (`--arena quad`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 26 / 0 of 64 | 31 / 1 of 64 | 3 of 23 |
| **`wct_walls_clean_s4`** | 35 / 1 of 64 | 38 / 0 of 64 | 2 of 22 |
| **Super Visual Mimic, released policy** | 19 / 11 of 64 | 7 / 50 of 64 | 0 of 21 |

### Cerebellum match 6: cerebellum against cerebellum, arena WCT Quad

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_quad12`](records/cerebellums_fixed_rules_quad12).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 23 of 32 | 6 of 16 | 4 of 16 | 13 | 1 |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 23 of 32 | 6 of 16 | 3 of 16 | 14 | 0 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 2 of 32 | 0 of 16 | 1 of 16 | 1 | 27 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 5 | 3 | 0 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 1 | 1 | 1 | 5 |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 4 | 4 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 2 | 0 | 0 | 6 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 0 | 8 | 0 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 0 | 8 | 0 |

### Cerebellum match 5: cerebellum against cerebellum, arena WCT 8 m Quad

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_quad8`](records/cerebellums_fixed_rules_quad8).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 24 of 32 | 10 of 16 | 0 of 16 | 14 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 23 of 32 | 11 of 16 | 1 of 16 | 11 | 2 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 1 of 32 | 0 of 16 | 0 of 16 | 1 | 24 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 7 | 1 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 0 | 0 | 5 |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 7 | 0 | 1 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 0 | 1 | 3 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 0 | 8 | 0 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 0 | 8 | 0 |

### Cerebellum match 9: cerebellum against cerebellum, arena WCT Backyard, 2021

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_wct2021`](records/cerebellums_fixed_rules_wct2021).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 24 of 32 | 10 of 16 | 3 of 16 | 11 | 0 |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 22 of 32 | 9 of 16 | 2 of 16 | 11 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 2 of 32 | 0 of 16 | 1 of 16 | 1 | 22 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 6 | 2 | 0 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 1 | 0 | 3 |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 4 | 0 | 0 | 4 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 0 | 8 | 0 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 0 | 7 | 1 |

### Cerebellum match 7: cerebellum against cerebellum, arena WCT 2 arena, 2017

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_wct2017`](records/cerebellums_fixed_rules_wct2017).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 23 of 32 | 7 of 16 | 7 of 16 | 9 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 17 of 32 | 6 of 16 | 4 of 16 | 7 | 2 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 8 of 32 | 6 of 16 | 2 of 16 | 0 | 14 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 4 | 3 | 0 | 1 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 1 | 0 | 4 |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 3 | 4 | 1 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 3 | 1 | 0 | 4 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 2 | 3 | 3 | 0 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 4 | 1 | 3 | 0 |

### Cerebellum match 8: cerebellum against cerebellum, arena WCT arena, 2016

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_wct2016`](records/cerebellums_fixed_rules_wct2016).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 22 of 32 | 8 of 16 | 9 of 16 | 5 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 20 of 32 | 8 of 16 | 6 of 16 | 6 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 6 of 32 | 1 of 16 | 4 of 16 | 1 | 11 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 3 | 0 | 2 |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 4 | 4 | 0 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 1 | 0 | 3 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 5 | 3 | 0 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 1 | 3 | 3 | 1 |

### Cerebellum match 2: cerebellum against cerebellum, arena Kabaddi court

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_kabaddi`](records/cerebellums_fixed_rules_kabaddi).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 22 of 32 | 7 of 16 | 3 of 16 | 12 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 16 of 32 | 7 of 16 | 4 of 16 | 5 | 3 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 10 of 32 | 7 of 16 | 2 of 16 | 1 | 15 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 2 | 1 | 0 | 5 |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 4 | 2 | 2 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 3 | 1 | 1 | 3 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 2 | 1 | 5 | 0 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 5 | 1 | 2 | 0 |

### Cerebellum match 3: cerebellum against cerebellum, arena Kho-kho field

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_khokho`](records/cerebellums_fixed_rules_khokho).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 23 of 32 | 2 of 16 | 13 of 16 | 8 | 1 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 19 of 32 | 4 of 16 | 9 of 16 | 6 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 6 of 32 | 3 of 16 | 3 of 16 | 0 | 12 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 1 | 5 | 1 | 1 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 1 | 2 | 0 | 5 |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 0 | 8 | 0 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 1 | 0 | 3 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 1 | 5 | 2 | 0 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 2 | 4 | 2 | 0 |

### Cerebellum match 4: cerebellum against cerebellum, arena Parkour park

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_parkour`](records/cerebellums_fixed_rules_parkour).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 25 of 32 | 6 of 16 | 10 of 16 | 9 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 22 of 32 | 5 of 16 | 9 of 16 | 8 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 1 of 32 | 0 of 16 | 1 of 16 | 0 | 16 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 1 | 7 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 5 | 0 | 0 | 3 |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 0 | 7 | 1 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 5 | 1 | 0 | 2 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 3 | 5 | 0 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 2 | 6 | 0 |

### Cerebellum match 10: cerebellum against cerebellum, arena RoboMaster 2022 Battlefield

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules_rmua2022`](records/cerebellums_fixed_rules_rmua2022).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 20 of 32 | 12 of 16 | 1 of 16 | 7 | 2 |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 19 of 32 | 11 of 16 | 1 of 16 | 7 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 9 of 32 | 6 of 16 | 0 of 16 | 3 | 14 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 8 | 0 | 0 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 0 | 2 | 2 |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 8 | 0 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 0 | 1 | 4 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 2 | 1 | 5 | 0 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 4 | 1 | 3 | 0 |

### Cerebellum match 1: cerebellum against cerebellum, arena WCT Quad, version 3

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the cerebellum that fell. Records: [`records/cerebellums_fixed_rules`](records/cerebellums_fixed_rules).

| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |
|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | 25 of 32 | 12 of 16 | 6 of 16 | 7 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | 16 of 32 | 6 of 16 | 3 of 16 | 7 | 0 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | 7 of 32 | 2 of 16 | 5 of 16 | 0 | 14 |

Pair by pair, the same games:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 7 | 0 | 0 | 1 |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 4 | 4 | 0 | 0 |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 2 | 5 | 0 | 1 |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 2 | 6 | 0 |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 2 | 0 | 6 | 0 |

<!-- end of tables -->

A win is a tag as chaser or an escape as evader. Between brains, a game that ends in a fall counts for neither side
and is left out of both totals; between cerebellums, a fall is the loss of the one that fell. The full tables of a match, with intervals and tests, come from
[`benchmark/analyse.py`](benchmark/analyse.py).

## Enter a brain

1. Make your brain a player program: it reads one JSON line per turn and writes one back
   ([`benchmark/README.md`](benchmark/README.md)). [`examples/command_player.py`](examples/command_player.py) is a
   complete one without a model; [`benchmark/seeker.py`](benchmark/seeker.py) is one for the onboard RGB camera track;
   [`examples/openai_player.py`](examples/openai_player.py) is one for any model behind an OpenAI-compatible chat API.
   Play on a processor without AVX-512 (`grep avx512 /proc/cpuinfo` finds nothing): games recorded on one that has it
   do not replay on the others.
2. Play the reference match, 16 games against the fixed rules:

   ```bash
   python benchmark/play.py --match NAME,rules --player "NAME=command:python my_brain.py" --seeds 8 --out records/NAME_vs_rules
   ```

   For the onboard RGB camera track add `--track rgb`: the brain then gets pictures in place of positions.

3. If you can run other brains too, play them a round robin the same way (`--match NAME,OTHER,...`) into another folder
   of `records/`.
4. Add your brain to `brains` in [`leaderboard.json`](leaderboard.json), with its `source` (who makes the model, its
   exact name and version, how it is called), and your folders to `reference` (and `matches`), then run
   `python benchmark/leaderboard.py`.
5. Open a pull request with the records, `leaderboard.json` and the rewritten `LEADERBOARD.md`. Say exactly what
   answered: model and version, effort or sampling settings, tools, and anything it was given beyond the benchmark's
   own system text and turns.

A brain can be put on the human scale as well, on one of the board's cerebellums
([`benchmark/README.md`](benchmark/README.md#the-human-scale)). `--search --keep --arena quad12 --seeds 4 --cerebellum moves-robust-s2
--out records/human_scale_brains` plays the 32 games that every brain in [the table](#brains-on-the-human-scale) has played.

What gets checked: `python benchmark/play.py --replay records/NAME_vs_rules --out runs/verify` must replay every game
exactly. That proves the recorded answers give the recorded games on the stated cerebellum: every record names the
cerebellum of each robot. It cannot prove what
produced the answers, so the description in step 5 matters.

## Enter a cerebellum

1. Export a policy for the same robot, camera and command set as [`policy/`](policy): `policy.onnx` and `meta.json`, as
   Super Visual Mimic's exporter writes them.
   It must turn on the spot (commands 12 and 13), as `policy/` does: the driver relies on it.
2. Measure its moves and the crossings its driver can prove in the arena a game is played in, version 4 of the 12 m
   WCT Quad, then play the reference games there, 64 without walls and 64 with them (these scripts take version 3
   unless told):

   ```bash
   python humanoid/moves.py --out runs/NAME --policy DIR --seeds 4 --workers 16 --arena arena/wct_quad_v4.xml
   python humanoid/doors.py --moves runs/NAME/moves.json --out runs/NAME --policy DIR --spot-turns --workers 16 --arena arena/wct_quad_v4.xml
   python humanoid/game.py --moves runs/NAME/moves.json --doors runs/NAME/doors.json --out runs/NAME --policy DIR --spot-turns --chases 64 --workers 16 --arena arena/wct_quad_v4.xml
   python humanoid/game.py --moves runs/NAME/moves.json --doors runs/NAME/doors.json --out runs/NAME --policy DIR --spot-turns --chases 64 --workers 16 --arena arena/wct_quad_v4_walls.xml
   ```

3. Put it in this folder: `policy.onnx` and `meta.json` into `policies/NAME/`, and `moves.json`, `doors.json` and the two
   `game_rules_vs_rules_*.json` from `runs/NAME/` into `data/NAME/quad12/`. Add it to `cerebellums` in
   [`leaderboard.json`](leaderboard.json), with `"policy": "policies/NAME"`, `"data": "data/NAME"`, `"spot_turns": true`,
   as `play` the name it plays under (letters, digits and hyphens), its `source` (who trained it, with what code and
   data) and the `licence` of its weights.
4. Play it against the cerebellums on the board, each robot under its own and the reference brain on both sides, 8
   seeds for every pair and way:

   ```bash
   python benchmark/play.py --match rules@NAME,rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out records/NAME_vs_cerebellums
   ```

   (`play.py` takes a cerebellum's measurements for the arena of the game from `data/NAME/<arena>/`; those of
   version 3 of the 12 m arena, `--arena quad`, lie in `data/NAME/` itself.)

   Add that folder to `duels` in `leaderboard.json`.
5. Put it on [the human scale](#the-human-scale): measure its moves and crossings in World Chase Tag's other four arenas
   too (step 2 with `arena/wct_quad8.xml`, `wct_2021.xml`, `wct_2017.xml`, `wct_2016.xml`, into `data/NAME/quad8/`,
   `wct2021/`, `wct2017/`, `wct2016/`), then play the 1,200 games against the stand-in for an athlete. The tables of the
   others stay as they are:

   ```bash
   python benchmark/human_scale.py --cerebellum NAME --arena quad12,quad8,wct2021,wct2017,wct2016 --out records/human_scale --workers 16
   ```

   Then run `python benchmark/leaderboard.py`, which writes every table of this page.
6. Open a pull request. Add the weights if you may share them, or say where they are; a cerebellum whose weights
   nobody can get is listed as such, and its matches cannot be replayed by others.

Brains can then be played on it, `python benchmark/play.py --policy NAME ...`, and against a brain on another one,
`--match mine@NAME,mine@moves-robust-s2`.

## Enter an arena

An arena must be a place that exists, with a public source for its measures: a competition arena, the court of a
sport, a park or a playground as built or as sold. An arena made up for the benchmark is not taken.

1. Write it as `arena/NAME.xml` and `arena/NAME_walls.xml`, with what [`arena/README.md`](arena/README.md) asks of an
   arena file, and say in the file where every number comes from.
2. Add it to `ARENAS` in [`benchmark/play.py`](benchmark/play.py), to `SETTING` in
   [`benchmark/brief.py`](benchmark/brief.py) (the two sentences a brain is told about it) and to `arenas` in
   [`leaderboard.json`](leaderboard.json).
3. Measure the cerebellums of the board in it, with the commands of [Enter a cerebellum](#enter-a-cerebellum), step 2,
   and `--arena arena/NAME.xml` (`arena/NAME_walls.xml` for the games with walls), into `data/<cerebellum>/NAME/`.
4. Play their round robin there, `python benchmark/play.py --arena NAME --match rules@moves-robust-s2,rules@walls-clean-s4,rules@released --seeds 8 --out records/cerebellums_fixed_rules_NAME`,
   add it to `duels`, run `python benchmark/leaderboard.py` and open a pull request.

## Rules for entries

- An arena with its boundary walls (the 12 m WCT Quad in its present version unless another is named), the chaser
  where the arena says, 30 s, an answer every 0.5 s, seeds 0 to 7.
- Between brains both robots run under one cerebellum; between cerebellums both are steered by one brain. An entry that
  changes both at once is welcome in `records/`, but it ranks neither layer.
- A brain sees only what its track gives it. It may take as long as it likes: the simulation waits.
- A turn without a valid answer counts as standing and as an invalid answer, whatever the reason on the brain's side: a
  reply that cannot be read, or a request that the model's own service refused. A fault on the way (a network error, an
  account's limit) is not an answer: such a call is made again.
- Nothing is tuned on the seeds it is scored on.
- An entry stays only as long as its records replay.
